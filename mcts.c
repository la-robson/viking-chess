/*
 * Tree search for many games at once, for network-guided self-play (selfplay.py).
 *
 * Each game has its own tree. One step collects at most one new position per game
 * (mc_collect), Python evaluates them together on the GPU, and mc_apply puts the
 * answers back. The search is Gumbel AlphaZero (Danihelka et al., ICLR 2022): the
 * root tries a sampled set of moves and halves it as simulations are spent, which
 * improves the policy even with very few simulations. Inside the tree, moves are
 * chosen so that visit counts follow the improved policy.
 *
 * Two pieces of exact knowledge are built in, because this game is decided by them:
 *   - a position where the player to move wins at once is scored as won, and moves
 *     that hand the opponent such a win are not searched if there is any other;
 *     if there is none, the position is lost;
 *   - these exact results are passed up the tree (MCTS-Solver, Winands et al., 2008).
 *
 * All values are from the point of view of the player to move in that position, in [-1, 1].
 */
#include "engine.c"
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#define LMAX 320 /* most moves considered in one position */
#define MAXDEPTH 128

typedef struct { uint8_t from, to; int8_t child_exact; int32_t child, visits; float logit, total; } Edge; /* total: for the player making the move */
typedef struct { int8_t b[N]; int8_t player, exact, expanded; int16_t n; int32_t edges; float value; int32_t visits; } Node;
typedef struct {
    Node *nodes; int nnodes, cap_nodes;
    Edge *edges; int nedges, cap_edges;
    uint64_t rng;
    int sims, done, considered, pending, active, depth;
    int path_node[MAXDEPTH], path_edge[MAXDEPTH];
    float gumbel[LMAX], prior[LMAX]; /* prior: the network's own logits at the root */
    float explore; /* share of the root's policy spread evenly over all its moves, so that none is out of reach */
    int schedule[1024];
    Rules R; /* every game may have its own */
    uint64_t *twice; int ntwice, cap_twice; /* positions that have come up twice in this game */
} Tree;
typedef struct { Tree *t; int games; float c_visit, c_scale; } Forest;

uint64_t mc_hash(const int8_t *b, int player) {
    uint64_t h = 0xcbf29ce484222325ULL + (uint64_t)player;
    for (int i = 0; i < N; i++) h = (h ^ (uint64_t)b[i]) * 0x100000001b3ULL;
    return h ^ (h >> 29);
}

typedef void (*GameFn)(void *ctx, size_t g);
static void each(int n, void *ctx, GameFn f) {
#ifdef __APPLE__
    if (n > 8) { dispatch_apply_f((size_t)n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ctx, f); return; }
#endif
    for (int i = 0; i < n; i++) f(ctx, (size_t)i);
}

void *mc_new(int games, const Rules *R, double c_visit, double c_scale, uint64_t seed) {
    Forest *f = calloc(1, sizeof(Forest));
    f->t = calloc((size_t)games, sizeof(Tree)); f->games = games;
    f->c_visit = (float)c_visit; f->c_scale = (float)c_scale;
    for (int g = 0; g < games; g++) { f->t[g].R = *R; f->t[g].rng = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(g + 1); next_random(&f->t[g].rng); }
    return f;
}
void mc_rules(void *p, int g, const Rules *R) { ((Forest *)p)->t[g].R = *R; }
void mc_explore(void *p, const float *share) { Forest *f = p; for (int g = 0; g < f->games; g++) f->t[g].explore = share[g]; }
/* Tells the search which positions of game g have come up twice, where repetition matters. */
void mc_twice(void *p, int g, int n, const uint64_t *hashes) {
    Tree *t = &((Forest *)p)->t[g];
    if (n > t->cap_twice) { t->cap_twice = n + 16; t->twice = realloc(t->twice, sizeof(uint64_t) * (size_t)t->cap_twice); }
    if (n) memcpy(t->twice, hashes, sizeof(uint64_t) * (size_t)n);
    t->ntwice = n;
}
void mc_free(void *p) {
    Forest *f = p;
    for (int g = 0; g < f->games; g++) { free(f->t[g].nodes); free(f->t[g].edges); free(f->t[g].twice); }
    free(f->t); free(f);
}

/* Plays a move on b; the result includes a third repetition, which wins for the attackers. */
static int make_in_game(const Tree *t, int8_t *b, int player, Move m) {
    int r = make(b, player, m, &t->R);
    if (r || !t->ntwice) return r;
    uint64_t h = mc_hash(b, 1 - player);
    for (int i = 0; i < t->ntwice; i++) if (t->twice[i] == h) return 1;
    return 0;
}

/* Adds a position to the tree and works out what can be known without the network. */
static int add_node(Tree *t, const int8_t *b, int player) {
    if (t->nnodes == t->cap_nodes) { t->cap_nodes = t->cap_nodes ? 2 * t->cap_nodes : 64; t->nodes = realloc(t->nodes, sizeof(Node) * (size_t)t->cap_nodes); }
    int id = t->nnodes++;
    Node *n = &t->nodes[id];
    memset(n, 0, sizeof(Node));
    memcpy(n->b, b, N); n->player = (int8_t)player; n->edges = t->nedges;
    int res = result_of(b, &t->R);
    if (res) { n->exact = (res == 1) == (player == 0) ? 1 : -1; n->value = n->exact; return id; }
    if (wins(b, player, &t->R, NULL, 1)) { n->exact = 1; n->value = 1; return id; }
    Move m[MAXMOVES];
    int k = gen_moves(b, player, &t->R, m), safe = 0;
    if (k > LMAX) k = LMAX;
    if (t->nedges + k > t->cap_edges) { t->cap_edges = 2 * (t->nedges + k) + 4096; t->edges = realloc(t->edges, sizeof(Edge) * (size_t)t->cap_edges); }
    for (int i = 0; i < k; i++) {
        int8_t c[N];
        memcpy(c, b, N);
        int r = make_in_game(t, c, player, m[i]);
        if (r == player + 1) { n->exact = 1; n->value = 1; return id; } /* a ring, a fort or a repetition */
        if (r || wins(c, 1 - player, &t->R, NULL, 1)) continue;
        t->edges[t->nedges + safe++] = (Edge){m[i].from, m[i].to, 0, -1, 0, 0.f, 0.f};
    }
    if (safe == 0) { n->exact = -1; n->value = -1; return id; }
    n->n = (int16_t)safe; t->nedges += safe;
    return id;
}

/* Which visit count the next root simulation should top up, for sequential halving. */
static void halving(int moves, int sims, int *out) {
    if (moves <= 1) { for (int i = 0; i < sims; i++) out[i] = i; return; }
    int rounds = 0, visits[LMAX] = {0}, k = 0, left = moves;
    while ((1 << rounds) < moves) rounds++;
    while (k < sims) {
        int extra = sims / (rounds * left);
        if (extra < 1) extra = 1;
        for (int e = 0; e < extra && k < sims; e++)
            for (int i = 0; i < left && k < sims; i++) out[k++] = visits[i]++;
        left = left / 2 < 2 ? 2 : left / 2;
    }
}

/* Starts a search. `noise` scales the Gumbel noise: 1 for self-play, 0 for best play. */
typedef struct { Forest *f; const int8_t *boards, *players; const int32_t *sims; int considered; float noise; } StartCtx;
static void start_one(void *p, size_t g) {
    StartCtx *x = p; Tree *t = &x->f->t[g];
    if (x->sims[g] < 0) return; /* leave this game's search as it is */
    t->nnodes = t->nedges = 0; t->done = 0; t->pending = -1; t->sims = x->sims[g]; t->active = t->sims > 0;
    if (!t->active) return;
    add_node(t, x->boards + g * N, x->players[g]);
    Node *r = &t->nodes[0];
    if (r->exact) { t->done = t->sims; return; }
    if (r->n == 1) t->sims = 1;
    for (int i = 0; i < r->n; i++) {
        double u = uniform(&t->rng);
        t->gumbel[i] = x->noise * (float)-log(-log(u < 1e-12 ? 1e-12 : u));
    }
    t->considered = r->n < x->considered ? r->n : x->considered;
    if (t->sims > 1024) t->sims = 1024;
    halving(t->considered, t->sims, t->schedule);
}
void mc_start(void *p, const int8_t *boards, const int8_t *players, const int32_t *sims, int considered, double noise) {
    StartCtx x = {p, boards, players, sims, considered, (float)noise};
    each(x.f->games, &x, start_one);
}

/* Improved policy of an expanded node: softmax(logit + s * Q), with unvisited moves
   given a value mixed from the network's and the visited ones'. Q is put in [0, 1]. */
static void improved(const Forest *f, const Tree *t, const Node *n, float *score, float *prob) {
    const Edge *e = &t->edges[n->edges];
    float top = -INFINITY, sum = 0, seen = 0, weighted = 0; int total = 0, most = 0;
    for (int i = 0; i < n->n; i++) if (e[i].logit > top) top = e[i].logit;
    for (int i = 0; i < n->n; i++) {
        prob[i] = expf(e[i].logit - top); sum += prob[i];
        if (e[i].visits) { seen += prob[i]; weighted += prob[i] * e[i].total / e[i].visits; total += e[i].visits; if (e[i].visits > most) most = e[i].visits; }
    }
    float mix = total ? (n->value + total * weighted / seen) / (1 + total) : n->value, scale = (f->c_visit + most) * f->c_scale;
    top = -INFINITY;
    for (int i = 0; i < n->n; i++) {
        float q = e[i].child_exact ? -e[i].child_exact : e[i].visits ? e[i].total / e[i].visits : mix;
        score[i] = e[i].logit + scale * (q + 1) * 0.5f;
        if (e[i].child_exact == 1) score[i] -= 1000.f; /* known to lose */
        if (score[i] > top) top = score[i];
    }
    sum = 0;
    for (int i = 0; i < n->n; i++) { prob[i] = expf(score[i] - top); sum += prob[i]; }
    for (int i = 0; i < n->n; i++) prob[i] /= sum;
}

static int choose(Forest *f, Tree *t, int id) {
    Node *n = &t->nodes[id]; const Edge *e = &t->edges[n->edges];
    float score[LMAX], prob[LMAX], best = -INFINITY; int pick = 0, total = 0;
    improved(f, t, n, score, prob);
    if (id == 0) {
        int want = t->schedule[t->done];
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < n->n; i++) {
                if (pass == 0 && e[i].visits != want) continue;
                if (e[i].child_exact == 1 && pass == 0) continue; /* a refuted move is not worth another look */
                float v = t->gumbel[i] + score[i];
                if (v > best) { best = v; pick = i; }
            }
            if (best > -INFINITY) break;
        }
        return pick;
    }
    for (int i = 0; i < n->n; i++) total += e[i].visits;
    for (int i = 0; i < n->n; i++) {
        float v = prob[i] - (float)e[i].visits / (1 + total);
        if (v > best) { best = v; pick = i; }
    }
    return pick;
}

/* Sends a result up the path. `value` is for the player to move at the last node. */
static void backup(Tree *t, float value) {
    int last = t->depth;
    int8_t exact = t->nodes[t->path_node[last]].exact;
    for (int d = last; d >= 0; d--) {
        Node *n = &t->nodes[t->path_node[d]];
        n->visits++;
        if (d == 0) break;
        Node *up = &t->nodes[t->path_node[d - 1]];
        Edge *e = &t->edges[up->edges + t->path_edge[d - 1]];
        value = -value;
        e->visits++; e->total += value;
        if (exact) {
            e->child_exact = exact;
            exact = 0;
            if (e->child_exact == -1) { up->exact = 1; exact = 1; value = 1; }
            else {
                int all = 1;
                for (int i = 0; i < up->n && all; i++) all = t->edges[up->edges + i].child_exact == 1;
                if (all) { up->exact = -1; exact = -1; value = -1; }
            }
        }
    }
    t->done++;
}

/* Runs one game's simulations until it needs the network or is finished. */
static void descend(void *p, size_t g) {
    Forest *f = p; Tree *t = &f->t[g];
    t->pending = -1;
    if (!t->active) return;
    if (!t->nodes[0].expanded && !t->nodes[0].exact) { t->pending = 0; t->depth = 0; return; }
    while (t->done < t->sims && !t->nodes[0].exact) {
        int id = 0, d = 0;
        for (;;) {
            t->path_node[d] = id;
            Node *n = &t->nodes[id];
            if (n->exact || !n->expanded || d == MAXDEPTH - 1) break;
            int i = choose(f, t, id);
            Edge *e = &t->edges[n->edges + i];
            t->path_edge[d] = i;
            if (e->child < 0) {
                int8_t b[N];
                int player = n->player, at_edge = n->edges + i;
                memcpy(b, n->b, N);
                make(b, player, (Move){e->from, e->to}, &t->R);
                int child = add_node(t, b, 1 - player); /* may move both arrays */
                t->edges[at_edge].child = child;
            }
            id = t->edges[t->nodes[id].edges + i].child;
            d++;
        }
        t->depth = d;
        Node *leaf = &t->nodes[id];
        if (leaf->exact) backup(t, leaf->exact);
        else if (leaf->expanded) backup(t, leaf->value);
        else { t->pending = id; return; }
    }
}

/* Collects the positions that need the network. Returns how many; `game[i]` says whose. */
int mc_collect(void *p, int8_t *boards, int8_t *players, int32_t *legal, int32_t *count, int32_t *game) {
    Forest *f = p; int m = 0;
    each(f->games, f, descend);
    for (int g = 0; g < f->games; g++) {
        Tree *t = &f->t[g];
        if (t->pending < 0) continue;
        Node *n = &t->nodes[t->pending];
        memcpy(boards + m * N, n->b, N); players[m] = n->player; count[m] = n->n; game[m] = g;
        for (int i = 0; i < n->n; i++) { Edge *e = &t->edges[n->edges + i]; legal[m * LMAX + i] = e->from * N + e->to; }
        for (int i = n->n; i < LMAX; i++) legal[m * LMAX + i] = 0;
        m++;
    }
    return m;
}

/* Mixes an even share for every move into the root's policy. The network's own logits are kept for mc_finish. */
static void spread(Tree *t, const Node *r) {
    Edge *e = &t->edges[r->edges];
    float top = -INFINITY, sum = 0;
    for (int i = 0; i < r->n; i++) { t->prior[i] = e[i].logit; if (e[i].logit > top) top = e[i].logit; }
    for (int i = 0; i < r->n; i++) sum += expf(e[i].logit - top);
    for (int i = 0; i < r->n; i++) e[i].logit = logf((1 - t->explore) * expf(e[i].logit - top) / sum + t->explore / r->n);
}

void mc_apply(void *p, int m, const int32_t *game, const float *logits, int stride, const float *values) {
    Forest *f = p;
    for (int k = 0; k < m; k++) {
        Tree *t = &f->t[game[k]];
        Node *n = &t->nodes[t->pending];
        for (int i = 0; i < n->n; i++) t->edges[n->edges + i].logit = logits[k * stride + i];
        n->value = values[k]; n->expanded = 1;
        if (t->pending == 0 && t->explore > 0) spread(t, n);
        if (t->pending == 0) n->visits = 1; else backup(t, n->value);
        t->pending = -1;
    }
}

/* The outcome of each search: the move to play, the root's value, and the improved
   policy as (action, probability) pairs. exact is +1 or -1 if the result is proven.
   With `ready`, only finished searches are reported, and marked there. */
int mc_finish(void *p, uint8_t *ready, int32_t *action, float *value, int32_t *exact, int32_t *count, int32_t *actions, float *probs) {
    Forest *f = p; int nodes = 0;
    for (int g = 0; g < f->games; g++) {
        Tree *t = &f->t[g];
        if (ready) {
            ready[g] = t->active && t->pending < 0 && (t->done >= t->sims || (t->nnodes && t->nodes[0].exact));
            if (!ready[g]) continue;
            t->active = 0;
        }
        action[g] = -1; count[g] = 0; value[g] = 0; exact[g] = 0;
        if (!ready && !t->active) continue;
        Node *r = &t->nodes[0]; const Edge *e = &t->edges[r->edges];
        nodes += t->nnodes; exact[g] = r->exact;
        int32_t *a = actions + g * LMAX; float *q = probs + g * LMAX;
        if (r->exact && !r->expanded) { /* decided at once: any winning move, or any move at all */
            Move m[MAXMOVES];
            int k = r->exact == 1 ? wins(r->b, r->player, &t->R, m, 0) : gen_moves(r->b, r->player, &t->R, m);
            if (r->exact == 1 && k == 0) { /* won by a ring, a fort or a repetition: find the moves that do it */
                Move all[MAXMOVES];
                int n = gen_moves(r->b, r->player, &t->R, all);
                for (int i = 0; i < n; i++) {
                    int8_t c[N];
                    memcpy(c, r->b, N);
                    if (make_in_game(t, c, r->player, all[i]) == r->player + 1) m[k++] = all[i];
                }
            }
            if (k > LMAX) k = LMAX;
            for (int i = 0; i < k; i++) { a[i] = action_of(m[i]); q[i] = 1.f / k; }
            count[g] = k; value[g] = r->exact; action[g] = k ? a[next_random(&t->rng) % k] : 0;
            continue;
        }
        if (t->explore > 0) { /* moves it never got to keep the network's opinion of them, or the policy would blur */
            float top = -INFINITY, sum = 0;
            for (int i = 0; i < r->n; i++) if (t->prior[i] > top) top = t->prior[i];
            for (int i = 0; i < r->n; i++) sum += expf(t->prior[i] - top);
            for (int i = 0; i < r->n; i++) if (!e[i].visits) t->edges[r->edges + i].logit = t->prior[i] - top - logf(sum);
        }
        float score[LMAX], best = -INFINITY; int most = 0, pick = 0;
        improved(f, t, r, score, q);
        float total = r->value; int visits = 1;
        for (int i = 0; i < r->n; i++) {
            a[i] = e[i].from * N + e[i].to;
            if (e[i].visits > most) most = e[i].visits;
            total += e[i].total; visits += e[i].visits;
        }
        for (int i = 0; i < r->n; i++) {
            float v = t->gumbel[i] + score[i] + (e[i].visits == most ? 10000.f : 0.f) + (e[i].child_exact == -1 ? 1e6f : 0.f) - (e[i].child_exact == 1 ? 1e5f : 0.f);
            if (v > best) { best = v; pick = i; }
        }
        count[g] = r->n; action[g] = a[pick]; value[g] = r->exact ? r->exact : total / visits;
    }
    return nodes;
}
int mc_lmax(void) { return LMAX; }

/* Legal moves of many positions at once, padded with 0 to LMAX. */
typedef struct { const int8_t *b, *player; const Rules *R; int32_t *legal, *count; } LegalCtx; /* one Rules per position */
static void legal_one(void *p, size_t i) {
    LegalCtx *x = p; Move m[MAXMOVES];
    int n = gen_moves(x->b + i * N, x->player[i], x->R + i, m);
    if (n > LMAX) n = LMAX;
    x->count[i] = n;
    for (int k = 0; k < LMAX; k++) x->legal[i * LMAX + k] = k < n ? action_of(m[k]) : 0;
}
void mc_legal(int n, const int8_t *b, const int8_t *player, const Rules *R, int32_t *legal, int32_t *count) {
    LegalCtx x = {b, player, R, legal, count};
    each(n, &x, legal_one);
}
