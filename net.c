/*
 * The symmetric graph network of graph_net.py on the processor, for self-play.
 *
 * PyTorch evaluates it as dense matrices, which suits a GPU. Here the edges are
 * followed directly (a line of sight is one lookup, an average along a line is a
 * difference of running totals), and only the small matrix products go to Apple's
 * Accelerate library. test_net.py checks the outputs against PyTorch.
 *
 * mc_run plays the search of many games to the end with this network, spread over
 * the processor's cores, without going back to Python.
 */
#ifdef __APPLE__ /* first, because engine.c defines short macro names */
#include <Accelerate/Accelerate.h>
#endif
#include "mcts.c"
/* Let the compiler reorder and vectorise sums in this file only: the search uses infinities. */
#pragma clang fp reassociate(on) contract(fast)
#ifdef __APPLE__
#define GEMM(m, n, k, A, lda, B, ldb, beta, C, ldc) \
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.f, A, lda, B, ldb, beta, C, ldc)
#else
static void GEMM(int m, int n, int k, const float *A, int lda, const float *B, int ldb, float beta, float *C, int ldc) {
    for (int i = 0; i < m; i++) {
        float *c = C + i * ldc;
        for (int j = 0; j < n; j++) c[j] *= beta;
        for (int p = 0; p < k; p++) { float a = A[i * lda + p]; for (int j = 0; j < n; j++) c[j] += a * B[p * ldb + j]; }
    }
}
#endif

#define MAXB 64
#define CHUNK 8 /* positions per network pass: small enough to stay in a core's cache */
/* Weights are stored transposed (inputs x outputs), as GEMM wants them. */
typedef struct { const float *norm_w, *norm_b, *msg, *axis_w, *axis_b, *own_w, *own_b, *out_w, *out_b, *ctx1_w, *ctx1_b, *ctx2_w, *ctx2_b; } Layer;
typedef struct {
    int C, M, L, D, K, H, groups, context, rules, first; /* first: channels normalised apart from the rest, or 0 */
    float *data;
    const float *piece, *place, *rule_w, *goal, *special, *norm_w, *norm_b;
    Layer layer[24];
    const float *start_w, *start_b, *land_w, *land_b, *sbias_w, *sbias_b, *lbias_w, *lbias_b, *dist;
    const float *sq_w, *sq_b, *v1_w, *v1_b, *v2_w, *v2_b;
    int32_t orbit[N]; float share[N];
} Net;

/* `flat` holds every array in the order below; see fast_net.py. */
void *net_new(const int32_t *shape, const float *flat, int64_t size, const int32_t *orbit) {
    Net *n = calloc(1, sizeof(Net));
    n->C = shape[0]; n->M = shape[1]; n->L = shape[2]; n->D = shape[3]; n->K = shape[4]; n->H = shape[5]; n->groups = shape[6]; n->context = shape[7]; n->rules = shape[8]; n->first = shape[9];
    if (n->L > 24 || n->C > 128 || n->first >= n->C) { free(n); return NULL; }
    n->data = malloc(sizeof(float) * (size_t)size); memcpy(n->data, flat, sizeof(float) * (size_t)size);
    const float *p = n->data; int C = n->C, M = n->M;
#define TAKE(field, count) n->field = p; p += (count)
    TAKE(piece, 8 * C); TAKE(place, n->groups * C); if (n->rules) { TAKE(rule_w, n->rules * C); TAKE(goal, C); TAKE(special, C); } TAKE(norm_w, C); TAKE(norm_b, C);
    for (int l = 0; l < n->L; l++) {
        TAKE(layer[l].norm_w, C); TAKE(layer[l].norm_b, C); TAKE(layer[l].msg, C * M);
        TAKE(layer[l].axis_w, 8 * M * C); TAKE(layer[l].axis_b, C); TAKE(layer[l].own_w, C * C); TAKE(layer[l].own_b, C);
        TAKE(layer[l].out_w, C * C); TAKE(layer[l].out_b, C);
        if (n->context) { TAKE(layer[l].ctx1_w, (2 * C + n->rules) * C); TAKE(layer[l].ctx1_b, C); TAKE(layer[l].ctx2_w, C * C); TAKE(layer[l].ctx2_b, C); }
    }
    TAKE(start_w, C * n->D); TAKE(start_b, n->D); TAKE(land_w, C * n->D); TAKE(land_b, n->D);
    TAKE(sbias_w, C); TAKE(sbias_b, 1); TAKE(lbias_w, C); TAKE(lbias_b, 1); TAKE(dist, S);
    TAKE(sq_w, C * n->K); TAKE(sq_b, n->K); TAKE(v1_w, n->K * n->groups * n->H); TAKE(v1_b, n->H); TAKE(v2_w, n->H); TAKE(v2_b, 1);
#undef TAKE
    if (p - n->data != size) { free(n->data); free(n); return NULL; }
    int in_group[N] = {0};
    for (int s = 0; s < N; s++) in_group[n->orbit[s] = orbit[s]]++;
    for (int s = 0; s < N; s++) n->share[s] = 1.f / in_group[orbit[s]];
    return n;
}
void net_free(void *p) { if (p) { free(((Net *)p)->data); free(p); } }

static void norm_part(const float *restrict x, float *restrict y, int rows, int C, int stride, const float *restrict w, const float *restrict b) {
    for (int i = 0; i < rows; i++, x += stride, y += stride) {
        float mean = 0, var = 0;
#pragma clang loop vectorize(enable)
        for (int k = 0; k < C; k++) mean += x[k];
        mean /= C;
        for (int k = 0; k < C; k++) { float d = x[k] - mean; var += d * d; }
        float inv = 1.f / sqrtf(var / C + 1e-5f);
        for (int k = 0; k < C; k++) y[k] = (x[k] - mean) * inv * w[k] + b[k];
    }
}

static void layer_norm(const Net *n, const float *x, float *y, int rows, const float *w, const float *b) {
    const int C = n->C, F = n->first;
    if (F) norm_part(x, y, rows, F, C, w, b);
    norm_part(x + F, y + F, rows, C - F, C, w + F, b + F);
}

/* Evaluates up to MAXB positions. `work` must hold net_work() floats. */
static int64_t net_work(const Net *n) { return (int64_t)MAXB * N * (5 * n->C + 2 * n->M + 2 * 8 * n->M + 2 * n->C + 4 * n->M) + 4 * MAXB * (2 * n->C + n->rules + n->K * n->groups + n->H) + (int64_t)MAXB * N * (2 * n->D + n->K) + 4096; }
static void net_forward(const Net *n, int B, const int8_t *boards, const int8_t *players, const Rules *rules, const int32_t *legal, const int32_t *count, int stride, float *logits, float *values, float *work) {
    const int C = n->C, M = n->M, rows = B * N;
    float *h = work, *x = h + rows * C, *m = x + rows * C, *pair = m + rows * M, *along = pair + 2 * rows * 8 * M, *total = along + 2 * rows * C, *delta = total + rows * C;
    float *rest = delta + rows * C;
    /* The first piece in sight and the last empty square, for every square and direction. */
    static _Thread_local int16_t sight[MAXB][N][4], last[MAXB][N][4];
    static _Thread_local float near[MAXB][N][4], inv[MAXB][N][4];
    int king[MAXB];
    for (int b = 0; b < B; b++) {
        const int8_t *p = boards + b * N;
        king[b] = find_king(p);
        float add[2][2][128] = {{{0}}}; /* what the rules add to a square: [is a goal][only the king may stop here] */
        if (n->rules) {
            float v[RULE_INPUTS], base[128] = {0};
            rules_vector(rules + b, v);
            for (int i = 0; i < n->rules; i++) if (v[i] != 0) for (int k = 0; k < C; k++) base[k] += v[i] * n->rule_w[i * C + k];
            for (int g = 0; g < 2; g++) for (int q = 0; q < 2; q++) for (int k = 0; k < C; k++) add[g][q][k] = base[k] + g * n->goal[k] + q * n->special[k];
        }
        for (int s = 0; s < N; s++) {
            const float *a = n->piece + (p[s] + 4 * players[b]) * C, *q = n->place + n->orbit[s] * C;
            float *y = h + (b * N + s) * C;
            const float *u = n->rules ? add[goal(s, rules + b)][restricted(s, rules + b)] : add[0][0];
            for (int k = 0; k < C; k++) y[k] = a[k] + q[k] + u[k];
        }
        /* up and left scan forwards, down and right backwards */
#define SCAN(d, s, prev, ok) do { int e = 0, f = -1; if (ok) { if (p[prev]) f = prev; else { e = (int)(empties[prev]) + 1; f = sight[b][prev][d]; } } \
            empties[s] = (int8_t)e; sight[b][s][d] = (int16_t)f; last[b][s][d] = (int16_t)(e ? ends[prev] : s); ends[s] = (int16_t)(e ? ends[prev] : s); \
            near[b][s][d] = f >= 0 ? 1.f / (e + 1) : 0.f; inv[b][s][d] = 1.f / (e ? e : 1); } while (0)
        int8_t empties[N]; int16_t ends[N];
        for (int s = 0; s < N; s++) SCAN(0, s, s - S, s >= S);
        for (int s = N - 1; s >= 0; s--) SCAN(1, s, s + S, s < N - S);
        for (int s = 0; s < N; s++) SCAN(2, s, s - 1, s % S > 0);
        for (int s = N - 1; s >= 0; s--) SCAN(3, s, s + 1, s % S < S - 1);
#undef SCAN
    }
    for (int l = 0; l < n->L; l++) {
        const Layer *w = &n->layer[l];
        layer_norm(n, h, x, rows, w->norm_w, w->norm_b);
        GEMM(rows, M, C, x, C, w->msg, M, 0.f, m, M);
        for (int b = 0; b < B; b++) {
            const float *v = m + b * N * M;
            float down[N][32], right[N][32]; /* running totals along columns and rows */
            for (int s = 0; s < N; s++)
                for (int k = 0; k < M; k++) {
                    down[s][k] = v[s * M + k] + (s >= S ? down[s - S][k] : 0.f);
                    right[s][k] = v[s * M + k] + (s % S ? right[s - 1][k] : 0.f);
                }
            static const float zero[32] = {0};
            for (int s = 0; s < N; s++) {
                float msg[4][4][32];
                const float *self = v + s * M;
                for (int d = 0; d < 4; d++) {
                    int st = d == 0 ? (s >= S ? s - S : -1) : d == 1 ? (s < N - S ? s + S : -1) : d == 2 ? (s % S ? s - 1 : -1) : (s % S < S - 1 ? s + 1 : -1);
                    int si = sight[b][s][d], e = last[b][s][d];
                    const float *a = st >= 0 ? v + st * M : zero, *g = si >= 0 ? v + si * M : zero;
                    float nr = near[b][s][d], iv = inv[b][s][d];
                    const float *sum = d < 2 ? &down[0][0] : &right[0][0];
                    const float *se = sum + e * 32, *ss = sum + s * 32, *ve = v + e * M;
                    for (int k = 0; k < M; k++) { msg[d][0][k] = a[k]; msg[d][1][k] = g[k]; msg[d][2][k] = g[k] * nr; }
                    if (d & 1) for (int k = 0; k < M; k++) msg[d][3][k] = (se[k] - ss[k]) * iv;
                    else for (int k = 0; k < M; k++) msg[d][3][k] = ((ss[k] - self[k]) - (se[k] - ve[k])) * iv;
                }
                for (int ax = 0; ax < 2; ax++) {
                    float *o = pair + ((size_t)(b * N + s) * 2 + ax) * 8 * M;
                    for (int t = 0; t < 4; t++) {
                        const float *p = msg[2 * ax][t], *q = msg[2 * ax + 1][t];
                        float *u = o + t * M, *z = o + (4 + t) * M;
                        for (int k = 0; k < M; k++) { u[k] = p[k] + q[k]; z[k] = p[k] * q[k]; }
                    }
                }
            }
        }
        GEMM(2 * rows, C, 8 * M, pair, 8 * M, w->axis_w, C, 0.f, along, C);
        for (int i = 0; i < rows; i++) {
            const float *a = along + 2 * i * C, *c = a + C; float *y = total + i * C;
            for (int k = 0; k < C; k++) { float p = a[k] + w->axis_b[k], q = c[k] + w->axis_b[k]; y[k] = (p > 0 ? p : 0.f) + (q > 0 ? q : 0.f) + w->own_b[k]; }
        }
        GEMM(rows, C, C, x, C, w->own_w, C, 1.f, total, C);
        if (n->context) {
            const int W = 2 * C + n->rules;
            float *in = rest, *mid = in + B * W, *cx = mid + B * C;
            for (int b = 0; b < B; b++) {
                float *u = in + b * W;
                for (int k = 0; k < C; k++) u[k] = 0.f;
                for (int s = 0; s < N; s++) for (int k = 0; k < C; k++) u[k] += x[(b * N + s) * C + k];
                for (int k = 0; k < C; k++) { u[k] /= N; u[C + k] = king[b] >= 0 ? x[(b * N + king[b]) * C + k] : 0.f; }
                if (n->rules) rules_vector(rules + b, u + 2 * C);
            }
            GEMM(B, C, W, in, W, w->ctx1_w, C, 0.f, mid, C);
            for (int b = 0; b < B; b++) for (int k = 0; k < C; k++) { float v = mid[b * C + k] + w->ctx1_b[k]; mid[b * C + k] = v > 0 ? v : 0.f; }
            GEMM(B, C, C, mid, C, w->ctx2_w, C, 0.f, cx, C);
            for (int b = 0; b < B; b++) for (int s = 0; s < N; s++) for (int k = 0; k < C; k++) total[(b * N + s) * C + k] += cx[b * C + k] + w->ctx2_b[k];
        }
        for (int i = 0; i < rows * C; i++) total[i] = total[i] > 0 ? total[i] : 0.f;
        GEMM(rows, C, C, total, C, w->out_w, C, 1.f, h, C);
        for (int i = 0; i < rows; i++) for (int k = 0; k < C; k++) h[i * C + k] += w->out_b[k];
    }
    layer_norm(n, h, x, rows, n->norm_w, n->norm_b);
    /* moves as edges */
    int D = n->D, K = n->K, G = n->groups;
    float *from = rest, *land = from + rows * D, *sq = land + rows * D, *pool = sq + rows * K, *hid = pool + B * K * G;
    GEMM(rows, D, C, x, C, n->start_w, D, 0.f, from, D);
    GEMM(rows, D, C, x, C, n->land_w, D, 0.f, land, D);
    float scale = 1.f / sqrtf((float)D);
    for (int b = 0; b < B; b++) {
        float bs[N], bl[N];
        for (int s = 0; s < N; s++) {
            const float *y = x + (b * N + s) * C; float u = n->sbias_b[0], v = n->lbias_b[0];
            for (int k = 0; k < C; k++) { u += y[k] * n->sbias_w[k]; v += y[k] * n->lbias_w[k]; }
            bs[s] = u; bl[s] = v;
        }
        for (int i = 0; i < count[b]; i++) {
            int a = legal[b * stride + i], f = a / N, t = a % N, dr = abs(f / S - t / S), dc = abs(f % S - t % S);
            const float *p = from + (b * N + f) * D, *q = land + (b * N + t) * D; float dot = 0;
            for (int k = 0; k < D; k++) dot += (p[k] + n->start_b[k]) * (q[k] + n->land_b[k]);
            logits[b * stride + i] = dot * scale + bs[f] + bl[t] + n->dist[dr > dc ? dr : dc];
        }
    }
    /* the value, from averages over symmetric groups of squares */
    GEMM(rows, K, C, x, C, n->sq_w, K, 0.f, sq, K);
    memset(pool, 0, sizeof(float) * (size_t)(B * K * G));
    for (int b = 0; b < B; b++)
        for (int s = 0; s < N; s++) {
            float *o = pool + b * K * G + n->orbit[s] * K; const float *y = sq + (b * N + s) * K;
            for (int k = 0; k < K; k++) { float v = y[k] + n->sq_b[k]; o[k] += (v > 0 ? v : 0.f) * n->share[s]; }
        }
    GEMM(B, n->H, K * G, pool, K * G, n->v1_w, n->H, 0.f, hid, n->H);
    for (int b = 0; b < B; b++) {
        float v = n->v2_b[0];
        for (int k = 0; k < n->H; k++) { float u = hid[b * n->H + k] + n->v1_b[k]; v += (u > 0 ? u : 0.f) * n->v2_w[k]; }
        values[b] = tanhf(v);
    }
}

typedef struct { const Net *n; int m, chunk, stride; const int8_t *b, *p; const Rules *r; const int32_t *legal, *count; float *logits, *values; } EvalCtx;
static void eval_chunk(void *v, size_t i) {
    EvalCtx *x = v; int a = (int)i * x->chunk, k = x->m - a < x->chunk ? x->m - a : x->chunk;
    float *work = malloc(sizeof(float) * (size_t)net_work(x->n));
    net_forward(x->n, k, x->b + a * N, x->p + a, x->r + a, x->legal + a * x->stride, x->count + a, x->stride, x->logits + a * x->stride, x->values + a, work);
    free(work);
}
void net_eval(void *net, int m, const int8_t *boards, const int8_t *players, const Rules *rules, const int32_t *legal, const int32_t *count, int stride, float *logits, float *values, int chunk, int threads) {
    EvalCtx x = {net, m, chunk, stride, boards, players, rules, legal, count, logits, values};
    int parts = (m + chunk - 1) / chunk;
#ifdef __APPLE__
    if (threads > 1) { dispatch_apply_f((size_t)parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &x, eval_chunk); return; }
#endif
    for (int i = 0; i < parts; i++) eval_chunk(&x, (size_t)i);
}

/* Runs the searches started with mc_start to the end. Games are split into `workers`
   groups; each group runs on a core of its own and evaluates its positions together. */
typedef struct { Forest *f; const Net *n; int workers; int64_t evals[256]; } RunCtx;
static void run_group(void *v, size_t w) {
    RunCtx *x = v; Forest *f = x->f;
    float *work = malloc(sizeof(float) * (size_t)net_work(x->n)), *logits = malloc(sizeof(float) * MAXB * LMAX);
    int8_t *boards = malloc(MAXB * N), players[MAXB]; int32_t *legal = malloc(sizeof(int32_t) * MAXB * LMAX), count[MAXB], who[MAXB]; float values[MAXB]; Rules rules[MAXB];
    int64_t evals = 0;
    for (;;) {
        int m = 0;
        for (int g = (int)w; g < f->games; g += x->workers) {
            Tree *t = &f->t[g];
            if (!t->active) continue;
            if (m == MAXB) break;
            descend(f, (size_t)g);
            if (t->pending < 0) continue;
            Node *q = &t->nodes[t->pending];
            memcpy(boards + m * N, q->b, N); players[m] = q->player; count[m] = q->n; who[m] = g; rules[m] = t->R;
            for (int i = 0; i < q->n; i++) { Edge *e = &t->edges[q->edges + i]; legal[m * LMAX + i] = e->from * N + e->to; }
            m++;
        }
        if (m == 0) break;
        for (int a = 0; a < m; a += CHUNK)
            net_forward(x->n, m - a < CHUNK ? m - a : CHUNK, boards + a * N, players + a, rules + a, legal + a * LMAX, count + a, LMAX, logits + a * LMAX, values + a, work);
        mc_apply(f, m, who, logits, LMAX, values);
        evals += m;
    }
    x->evals[w] = evals;
    free(work); free(logits); free(boards); free(legal);
}
int64_t mc_run(void *forest, void *net, int workers) {
    RunCtx x = {.f = forest, .n = net, .workers = workers > 256 ? 256 : workers};
#ifdef __APPLE__
    dispatch_apply_f((size_t)x.workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &x, run_group);
#else
    for (int w = 0; w < x.workers; w++) run_group(&x, (size_t)w);
#endif
    int64_t total = 0;
    for (int w = 0; w < x.workers; w++) total += x.evals[w];
    return total;
}
