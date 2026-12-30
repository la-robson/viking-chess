/*
 * Fast versions of the rules in game.py, the hand-written knowledge in heuristics.py
 * and the scripted players in scripted.py, plus a deeper search over the same
 * evaluation. fast_engine.py compiles and wraps this file. game.py stays the
 * reference: test_engine.py checks that the two agree position by position.
 *
 * Boards are 121 signed bytes, row by row: 0 empty, 1 attacker, 2 defender, 3 king.
 * Players: 0 attacker, 1 defender. Results: 0 game goes on, 1 attacker won, 2 defender won.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define S 11
#define N 121
#define MAXMOVES 512
#define THRONE 60
enum { EMPTY, ATT, DEF, KING };
enum { FOUR_WAY, TWO_WAY, TWO_WAY_OUTSIDE };
typedef struct {
    int32_t king_mode;
    int32_t edge;          /* the edge captures ordinary pieces */
    int32_t corner;
    int32_t edge_king;     /* the edge counts against the king */
    int32_t throne_pass;   /* ordinary pieces may slide across the empty throne */
    int32_t king_armed;    /* the king captures and helps to capture */
    int32_t sandwich;      /* moving between two enemies loses the moving piece */
    int32_t beside_throne; /* beside the throne the king must be held on every side */
    int32_t escape_edge;   /* the king escapes at any edge square; corners are ordinary squares */
    int32_t encircle;      /* the attackers win by shutting in the king and every defender */
    int32_t shieldwall;    /* a row along the edge can be captured together */
    int32_t fort;          /* the king wins in an unbreakable fort on the edge */
    int32_t repetition;    /* the defenders lose when a position comes up a third time */
    int32_t guard;         /* the last guard of a king held on his throne falls against him (Linnaeus, rule 10) */
} Rules;
typedef struct { uint8_t from, to; } Move;

static const int DR[4] = {-1, 1, 0, 0}, DC[4] = {0, 0, -1, 1};
static inline int is_corner(int s) { return s == 0 || s == 10 || s == 110 || s == 120; }
static inline int on_edge(int s) { return s < S || s >= N - S || s % S == 0 || s % S == S - 1; }
/* Only the king may stop here; empty, these squares are hostile. */
static inline int restricted(int s, const Rules *R) { return s == THRONE || (!R->escape_edge && is_corner(s)); }
/* Where the king wins. */
static inline int goal(int s, const Rules *R) { return R->escape_edge ? on_edge(s) : is_corner(s); }
static inline int at(int r, int c) { return r * S + c; }
static inline int inside(int r, int c) { return r >= 0 && r < S && c >= 0 && c < S; }
static int action_of(Move m) { return (m.from / S) * 1331 + (m.from % S) * 121 + m.to; }

static uint64_t next_random(uint64_t *s) { /* splitmix64 */
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double uniform(uint64_t *s) { return (next_random(s) >> 11) * (1.0 / 9007199254740992.0); }

static int find_king(const int8_t *b) {
    const int8_t *p = memchr(b, KING, N);
    return p ? (int)(p - b) : -1;
}

/* Legal moves, in the order game.py's mask lists them only after sorting by action. */
static int gen_moves(const int8_t *b, int player, const Rules *R, Move *out) {
    int n = 0;
    for (int s = 0; s < N; s++) {
        int piece = b[s];
        if (player == 0 ? piece != ATT : (piece != DEF && piece != KING)) continue;
        for (int d = 0; d < 4; d++) {
            int r = s / S + DR[d], c = s % S + DC[d];
            while (inside(r, c) && b[at(r, c)] == EMPTY) {
                int t = at(r, c);
                if (t == THRONE && piece != KING && !R->throne_pass) break;
                if (piece == KING || !restricted(t, R)) out[n++] = (Move){(uint8_t)s, (uint8_t)t};
                r += DR[d]; c += DC[d];
            }
        }
    }
    return n;
}

static inline int empty_hostile(const int8_t *b, int s, const Rules *R) {
    return restricted(s, R) && b[s] == EMPTY && (s == THRONE || R->corner);
}
/* Hostile to a piece of `player` that has just moved. */
static int hostile(const int8_t *b, int r, int c, int player, int for_king, const Rules *R) {
    if (!inside(r, c)) return for_king ? R->edge_king : R->edge;
    int s = at(r, c), p = b[s];
    if (for_king) { if (p == ATT) return 1; }
    else if (player == 1 ? p == ATT : (p == DEF || p == KING)) return 1;
    return empty_hostile(b, s, R);
}

static int result_of(const int8_t *b, const Rules *R) {
    int k = find_king(b);
    return k < 0 ? 1 : goal(k, R) ? 2 : 0;
}

static inline int step_from(int s, int d) {
    int r = s / S + DR[d], c = s % S + DC[d];
    return inside(r, c) ? at(r, c) : -1;
}

/* Have the attackers closed a ring around the king and every defender? A piece is
   shut in if it could not walk to the edge even through its own side. */
static int encircled(const int8_t *b) {
    uint8_t seen[N] = {0};
    int stack[N], n = 0, k = find_king(b);
    if (k < 0) return 0;
    seen[k] = 1; stack[n++] = k;
    while (n) { /* usually ends at once: the king's area touches the edge */
        int s = stack[--n];
        if (on_edge(s)) return 0;
        for (int d = 0; d < 4; d++) { int t = step_from(s, d); if (!seen[t] && b[t] != ATT) { seen[t] = 1; stack[n++] = t; } }
    }
    memset(seen, 0, N);
    for (int s = 0; s < N; s++) if (on_edge(s) && b[s] != ATT) { seen[s] = 1; stack[n++] = s; }
    while (n) {
        int s = stack[--n];
        if (b[s] == DEF) return 0;
        for (int d = 0; d < 4; d++) { int t = step_from(s, d); if (t >= 0 && !seen[t] && b[t] != ATT) { seen[t] = 1; stack[n++] = t; } }
    }
    return 1;
}

/* Is the king safe for good in a fort on the edge? Suppose the attackers could put a
   piece on every square outside. Defenders who could then be captured are removed,
   again and again; the fort stands if the king's area still holds no attacker. */
static int edge_fort(const int8_t *b, const Rules *R) {
    int k = find_king(b), stack[N];
    if (k < 0 || !on_edge(k)) return 0;
    uint8_t solid[N], area[N];
    for (int s = 0; s < N; s++) solid[s] = b[s] == DEF;
    for (;;) {
        int n = 0, room = 0, fell = 0;
        memset(area, 0, N);
        area[k] = 1; stack[n++] = k;
        while (n) {
            int s = stack[--n];
            if (b[s] == ATT) return 0;
            for (int d = 0; d < 4; d++) {
                int t = step_from(s, d);
                if (t < 0 || area[t] || solid[t] || (restricted(t, R) && t != THRONE)) continue;
                if (s == k && b[t] == EMPTY) room = 1;
                area[t] = 1; stack[n++] = t;
            }
        }
        if (!room) return 0;
#define OPEN(t) ((t) >= 0 && !solid[t] && !area[t]) /* an attacker, or a corner, could stand here */
        for (int s = 0; s < N; s++) {
            if (!solid[s]) continue;
            int gone = (OPEN(step_from(s, 0)) && OPEN(step_from(s, 1))) || (OPEN(step_from(s, 2)) && OPEN(step_from(s, 3)));
            if (!gone && R->shieldwall && on_edge(s)) /* a row of two or more on the edge, open in front and at both ends */
                for (int d = 0; d < 4 && !gone; d += 2) {
                    int out = step_from(s, 2 - d) < 0 ? 3 - d : step_from(s, 3 - d) < 0 ? 2 - d : -1; /* the way in from the edge */
                    if (out < 0) continue;
                    int len = 0, a = s, z = s, ok = 1;
                    while (step_from(a, d) >= 0 && solid[step_from(a, d)]) a = step_from(a, d);
                    while (step_from(z, d + 1) >= 0 && solid[step_from(z, d + 1)]) z = step_from(z, d + 1);
                    for (int t = a;; t = step_from(t, d + 1)) { len++; ok &= OPEN(step_from(t, out)); if (t == z) break; }
                    gone = len >= 2 && ok && OPEN(step_from(a, d)) && OPEN(step_from(z, d + 1));
                }
            if (gone) { solid[s] = 0; fell = 1; }
        }
#undef OPEN
        if (!fell) return 1;
    }
}

/* Shieldwall: a piece that lands on the edge and, with a friend or a corner at the far
   end, brackets a row of two or more enemies, each with an enemy of theirs in front,
   captures the row. A king in the row is not captured. */
static void shieldwall(int8_t *b, int player, int to, const Rules *R) {
    if (!on_edge(to)) return;
#define MINE(t) (player == 0 ? b[t] == ATT : (b[t] == DEF || (b[t] == KING && R->king_armed)))
#define THEIRS(t) (player == 0 ? (b[t] == DEF || b[t] == KING) : b[t] == ATT)
    for (int d = 0; d < 4; d++) {
        int row[S], n = 0, t = step_from(to, d), in = -1;
        for (int e = 0; e < 4; e++) if (e / 2 != d / 2 && step_from(to, e) < 0) in = e ^ 1; /* away from the edge */
        if (in < 0) continue;
        while (t >= 0 && THEIRS(t) && MINE(step_from(t, in))) { row[n++] = t; t = step_from(t, d); }
        if (n < 2 || t < 0 || !(MINE(t) || empty_hostile(b, t, R))) continue;
        for (int i = 0; i < n; i++) if (b[row[i]] != KING) b[row[i]] = EMPTY;
    }
#undef MINE
#undef THEIRS
}

/* With the king on his throne and attackers on its other three sides, the man on the
   fourth side can be captured against him. */
static int guard_falls(const int8_t *b, int far, const Rules *R) {
    return R->guard && far == THRONE && b[THRONE] == KING &&
           (b[THRONE - S] == ATT) + (b[THRONE + S] == ATT) + (b[THRONE - 1] == ATT) + (b[THRONE + 1] == ATT) == 3;
}

/* The result after `player` has moved. */
static int settle(const int8_t *b, int player, const Rules *R) {
    int res = result_of(b, R);
    if (res) return res;
    if (player == 0 && R->encircle && encircled(b)) return 1;
    if (player == 1 && R->fort && !R->escape_edge && edge_fort(b, R)) return 2;
    return 0;
}

/* Plays a legal move on the board, with captures. Mirrors HnefataflEnv._check_captures. */
static int make(int8_t *b, int player, Move m, const Rules *R) {
    int piece = b[m.from], r = m.to / S, c = m.to % S;
    b[m.to] = piece; b[m.from] = EMPTY;
    if (piece == KING) {
        int all = R->sandwich;
        for (int d = 0; d < 4 && all; d++) all = hostile(b, r + DR[d], c + DC[d], player, 1, R);
        if (all) b[m.to] = EMPTY;
        if (all || !R->king_armed) return settle(b, player, R);
    } else if (R->sandwich) if ((hostile(b, r, c - 1, player, 0, R) && hostile(b, r, c + 1, player, 0, R)) ||
        (hostile(b, r - 1, c, player, 0, R) && hostile(b, r + 1, c, player, 0, R))) {
        b[m.to] = EMPTY;
        return settle(b, player, R);
    }
    int friendly = player == 1 ? DEF : ATT;
    for (int d = 0; d < 4; d++) {
        int ar = r + DR[d], ac = c + DC[d], fr = r + 2 * DR[d], fc = c + 2 * DC[d];
        if (!inside(ar, ac)) continue;
        int a = at(ar, ac), target = b[a];
        if (player == 1 ? target != ATT : (target != DEF && target != KING)) continue;
        if (target == KING && (R->king_mode == FOUR_WAY || (R->king_mode == TWO_WAY_OUTSIDE && a == THRONE) ||
                               (R->beside_throne && (abs(a - THRONE) == 1 || abs(a - THRONE) == S)))) {
            int all = 1;
            for (int k = 0; k < 4 && all; k++) all = hostile(b, ar + DR[k], ac + DC[k], player, 1, R);
            if (all) b[a] = EMPTY;
        } else {
            int far;
            if (!inside(fr, fc)) far = target == KING ? R->edge_king : R->edge;
            else {
                int f = at(fr, fc);
                far = b[f] == friendly || empty_hostile(b, f, R) ||
                      (player == 1 ? b[f] == KING && R->king_armed : target == DEF && guard_falls(b, f, R));
            }
            if (far) b[a] = EMPTY;
        }
    }
    if (R->shieldwall) shieldwall(b, player, m.to, R);
    return settle(b, player, R);
}

static int slides_to_goal(const int8_t *b, int s, const Rules *R) {
    for (int d = 0; d < 4; d++) {
        int r = s / S + DR[d], c = s % S + DC[d];
        while (inside(r, c) && b[at(r, c)] == EMPTY) {
            if (goal(at(r, c), R)) return 1;
            r += DR[d]; c += DC[d];
        }
    }
    return 0;
}

/* heuristics.attacker_potential */
double potential(const int8_t *b, const Rules *R) {
    int king = find_king(b);
    if (king < 0) return 1.0;
    if (goal(king, R)) return -1.0;
    int att = 0, def = 0;
    for (int s = 0; s < N; s++) { att += b[s] == ATT; def += b[s] == DEF; }
    int room = 0, escapes = 0, open_corner = 0, pressure = 0;
    for (int d = 0; d < 4; d++) {
        int r = king / S + DR[d], c = king % S + DC[d];
        if (!inside(r, c)) { pressure++; continue; }
        if (b[at(r, c)] == ATT || (restricted(at(r, c), R) && b[at(r, c)] == EMPTY)) pressure++;
        while (inside(r, c) && b[at(r, c)] == EMPTY) {
            int s = at(r, c);
            room++;
            if (goal(s, R)) open_corner = 1;
            else if (slides_to_goal(b, s, R)) escapes++;
            r += DR[d]; c += DC[d];
        }
    }
    double material = (12 - def) / 12.0 - (24 - att) / 24.0;
    double v = 0.3 * material - 0.2 * (fmin(room, 16) / 16.0) - 0.25 * (fmin(escapes, 4) / 4.0)
             - 0.3 * open_corner + 0.25 * (pressure / 4.0);
    return fmax(-1.0, fmin(1.0, v));
}
static double potential_for(const int8_t *b, int side, const Rules *R) { double p = potential(b, R); return side == 0 ? p : -p; }

/* heuristics.winning_moves: only the moves that can possibly win. */
static int wins(const int8_t *b, int player, const Rules *R, Move *out, int first_only) {
    int king = find_king(b), n = 0;
    int8_t t[N];
    if (king < 0) return 0;
    for (int d = 0; d < 4; d++) {
        int r = king / S + DR[d], c = king % S + DC[d];
        if (player == 1) {
            while (inside(r, c) && b[at(r, c)] == EMPTY) {
                if (goal(at(r, c), R)) {
                    Move m = {(uint8_t)king, (uint8_t)at(r, c)};
                    memcpy(t, b, N);
                    if (make(t, 1, m, R) == 2) { if (out) out[n] = m; n++; if (first_only) return n; }
                }
                r += DR[d]; c += DC[d];
            }
        } else {
            if (!inside(r, c) || b[at(r, c)] != EMPTY || restricted(at(r, c), R)) continue;
            for (int e = 0; e < 4; e++) {
                int pr = r + DR[e], pc = c + DC[e];
                while (inside(pr, pc) && b[at(pr, pc)] == EMPTY && (at(pr, pc) != THRONE || R->throne_pass)) { pr += DR[e]; pc += DC[e]; }
                if (!inside(pr, pc) || b[at(pr, pc)] != ATT) continue;
                Move m = {(uint8_t)at(pr, pc), (uint8_t)at(r, c)};
                memcpy(t, b, N);
                if (make(t, 0, m, R) == 1) { if (out) out[n] = m; n++; if (first_only) return n; }
            }
        }
    }
    return n;
}

/* ---- the phone game's evaluation (phone/engine.js), in points, for the attacker ----
 * It knows two things the first one does not: a fork (a square from which the king
 * threatens two corners at once) decides the game, and attackers belong on the
 * squares that seal a corner (when corners are the goal). `mover` is the player to move. */
#define WIN 1000.0
static int open_routes(const int8_t *b, int k, const Rules *R) {
    int n = 0;
    for (int d = 0; d < 4; d++) {
        int r = k / S + DR[d], c = k % S + DC[d];
        while (inside(r, c) && b[at(r, c)] == EMPTY) {
            if (goal(at(r, c), R)) { n++; break; }
            r += DR[d]; c += DC[d];
        }
    }
    return n;
}
static int fork_squares(int8_t *b, int k, const Rules *R) {
    int n = 0;
    b[k] = EMPTY;
    for (int d = 0; d < 4; d++) {
        int r = k / S + DR[d], c = k % S + DC[d];
        while (inside(r, c) && b[at(r, c)] == EMPTY) {
            int s = at(r, c);
            if (!goal(s, R)) n += open_routes(b, s, R) >= 2;
            r += DR[d]; c += DC[d];
        }
    }
    b[k] = KING;
    return n;
}
static int king_distance(const int8_t *b, int k, int cap, const Rules *R) {
    uint8_t seen[N] = {0};
    int queue[N], head = 0, tail = 0, end;
    seen[k] = 1; queue[tail++] = k;
    for (int dist = 1; dist <= cap; dist++) {
        end = tail;
        if (head == end) break;
        for (; head < end; head++)
            for (int d = 0; d < 4; d++) {
                int r = queue[head] / S + DR[d], c = queue[head] % S + DC[d];
                while (inside(r, c) && b[at(r, c)] == EMPTY) {
                    int s = at(r, c);
                    if (goal(s, R)) return dist;
                    if (!seen[s]) { seen[s] = 1; queue[tail++] = s; }
                    r += DR[d]; c += DC[d];
                }
            }
    }
    return cap + 1;
}
/* Is the king one attacker away from capture, whether or not one can get there next move? */
static int one_short(const int8_t *b, int k, const Rules *R) {
    int kr = k / S, kc = k % S;
    if (R->king_mode == FOUR_WAY || (k == THRONE && R->king_mode == TWO_WAY_OUTSIDE) ||
        (R->beside_throne && (abs(k - THRONE) == 1 || abs(k - THRONE) == S))) {
        int missing = 0, gap = 0;
        for (int d = 0; d < 4; d++)
            if (!hostile(b, kr + DR[d], kc + DC[d], 0, 1, R)) {
                missing++;
                gap = inside(kr + DR[d], kc + DC[d]) && b[at(kr + DR[d], kc + DC[d])] == EMPTY;
            }
        return missing == 1 && gap;
    }
    for (int d = 0; d < 4; d++) {
        int r = kr + DR[d], c = kc + DC[d];
        if (inside(r, c) && b[at(r, c)] == EMPTY && !restricted(at(r, c), R) && hostile(b, kr - DR[d], kc - DC[d], 0, 1, R)) return 1;
    }
    return 0;
}
static const uint8_t GUARDS[12] = {2, 12, 22, 8, 20, 32, 88, 100, 112, 98, 108, 118};
double points(const int8_t *board, int mover, const Rules *R) {
    int8_t b[N];
    int k = find_king(board);
    if (k < 0) return WIN;
    if (goal(k, R)) return -WIN;
    int routes = open_routes(board, k, R);
    if (mover == 1 && routes) return -WIN + 50;
    if (mover == 0 && wins(board, 0, R, NULL, 1)) return WIN - 50;
    if (mover == 0 && routes >= 2) return -WIN + 100;
    memcpy(b, board, N);
    int forks = routes ? 0 : fork_squares(b, k, R);
    if (mover == 1 && forks) return -WIN + 150;
    int att = 0, def = 0, near = 0, guards = 0;
    for (int s = 0; s < N; s++) { att += b[s] == ATT; def += b[s] == DEF; }
    for (int d = 0; d < 4; d++) near += hostile(b, k / S + DR[d], k % S + DC[d], 0, 1, R);
    if (!R->escape_edge) for (int i = 0; i < 12; i++) guards += b[GUARDS[i]] == ATT;
    double v = 1.5 * (12 - def) - 1.0 * (24 - att) + 1.1 * king_distance(b, k, 4, R) + 0.9 * near + 0.8 * guards;
    if (mover == 0) return v - 2.5 * routes - 4.0 * (forks > 2 ? 2 : forks);
    return v - (one_short(b, k, R) ? 0.8 : 0);
}

/* ---- players with a style ------------------------------------------------- */
/* `points` with a strong taste added, for opponents that play quite differently from each other. `side` is the player
   with the taste (0 attackers, 1 defenders), and the value is for the attackers, as in `points`. */
enum { HUNTER = 2, RUSHER, WALL, EDGE };
static int reach_of_king(const int8_t *b, int k) { /* squares the king's side can get to without passing an attacker */
    uint8_t seen[N] = {0};
    int queue[N], head = 0, tail = 0;
    seen[k] = 1; queue[tail++] = k;
    while (head < tail) {
        int s = queue[head++];
        for (int d = 0; d < 4; d++) {
            int t = step_from(s, d);
            if (t >= 0 && !seen[t] && b[t] != ATT) { seen[t] = 1; queue[tail++] = t; }
        }
    }
    return tail;
}
static int rim(int s) { int r = s / S, c = s % S, a = r < c ? r : c, b = S - 1 - (r > c ? r : c); return a < b ? a : b; } /* steps to the nearest edge */
static double styled(const int8_t *b, int mover, int side, int style, const Rules *R) {
    double v = points(b, mover, R), taste = 0;
    if (v > WIN / 2 || v < -WIN / 2) return v; /* a win in sight comes before taste */
    int k = find_king(b), att = 0, def = 0;
    for (int s = 0; s < N; s++) { att += b[s] == ATT; def += b[s] == DEF; }
    if (style == HUNTER) taste = 4.0 * ((12 - def) - (24 - att)); /* takes pieces whenever it can */
    else if (style == RUSHER && side == 0) { /* everyone goes for the king, whatever it costs */
        for (int s = 0; s < N; s++) if (b[s] == ATT) taste -= 0.35 * (abs(s / S - k / S) + abs(s % S - k % S));
        taste += 0.7 * (24 - att);
    } else if (style == RUSHER) /* the king runs for it, and his guards don't matter */
        taste = 2.5 * king_distance(b, k, 4, R) + 0.6 * rim(k) - 1.2 * (12 - def);
    else if (style == WALL && side == 0) taste = -0.25 * reach_of_king(b, k) - 0.8 * (24 - att); /* shuts everyone in, slowly */
    else if (style == WALL) { /* the king stays at home behind his guards */
        for (int r = -2; r <= 2; r++) for (int c = -2; c <= 2; c++)
            if (inside(k / S + r, k % S + c) && b[at(k / S + r, k % S + c)] == DEF) taste -= abs(r) < 2 && abs(c) < 2 ? 1.2 : 0.5;
        taste += 1.5 * (12 - def) + 0.8 * (abs(k / S - 5) + abs(k % S - 5));
    } else if (style == EDGE && side == 0) { /* spreads out to watch every row and column, near the rim */
        int row[S] = {0}, col[S] = {0};
        for (int s = 0; s < N; s++) if (b[s] == ATT) { row[s / S] = col[s % S] = 1; taste += rim(s) < 2 ? 0.3 : 0; }
        for (int i = 0; i < S; i++) taste += 0.7 * (row[i] + col[i]);
    } else { /* takes the king to the edge with his guards around him, where the rules let him build a fort */
        taste = 1.6 * rim(k);
        for (int r = -2; r <= 2; r++) for (int c = -2; c <= 2; c++)
            if (inside(k / S + r, k % S + c) && b[at(k / S + r, k % S + c)] == DEF) taste -= 0.9;
    }
    return v + taste;
}
double style_points(const int8_t *b, int mover, int side, int style, const Rules *R) { return styled(b, mover, side, style, R); }

/* ---- search ------------------------------------------------------------- */
typedef struct { const Rules *R; int64_t nodes, budget; int eval, side; } Search; /* eval: 0 potential, 1 points, more for a style */
typedef struct { Move m; double key; } Scored;
static int by_key(const void *a, const void *b) {
    double x = ((const Scored *)a)->key, y = ((const Scored *)b)->key;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* Value for the player to move, looking `depth` moves ahead. A side that can win
   at once is credited with it even at depth 0, so the horizon is never a blunder. */
static double negamax(Search *q, const int8_t *b, int player, int depth, int ply, double alpha, double beta) {
    q->nodes++;
    if (wins(b, player, q->R, NULL, 1)) return WIN - ply;
    if (depth == 0 || q->nodes > q->budget) {
        if (q->eval == 0) return potential_for(b, player, q->R);
        double p = q->eval == 1 ? points(b, player, q->R) : styled(b, player, q->side, q->eval, q->R);
        return player == 0 ? p : -p;
    }
    Move moves[MAXMOVES];
    Scored list[MAXMOVES];
    int8_t t[N];
    int n = gen_moves(b, player, q->R, moves);
    if (n == 0) return -(WIN - ply);
    for (int i = 0; i < n; i++) {
        memcpy(t, b, N);
        int res = make(t, player, moves[i], q->R);
        if (res == player + 1) return WIN - ply; /* a ring or a fort, which wins() does not look for */
        list[i] = (Scored){moves[i], res ? -WIN : potential_for(t, player, q->R)};
    }
    if (depth > 1) qsort(list, n, sizeof(Scored), by_key);
    double best = -INFINITY;
    for (int i = 0; i < n; i++) {
        double v;
        if (list[i].key == -WIN) v = -(WIN - ply);
        else {
            memcpy(t, b, N);
            make(t, player, list[i].m, q->R);
            v = -negamax(q, t, 1 - player, depth - 1, ply + 1, -beta, -alpha);
        }
        if (v > best) best = v;
        if (best > alpha) alpha = best;
        if (alpha >= beta) break;
    }
    return best;
}

/* The rules as numbers for a network, in a fixed order (graph_net.RULE_INPUTS). */
#define RULE_INPUTS 16
void rules_vector(const Rules *R, float *v) {
    for (int k = 0; k < 3; k++) v[k] = R->king_mode == k;
    const int32_t rest[13] = {R->edge, R->corner, R->edge_king, R->throne_pass, R->king_armed, R->sandwich, R->beside_throne,
                              R->escape_edge, R->encircle, R->shieldwall, R->fort, R->repetition, R->guard};
    for (int k = 0; k < 13; k++) v[3 + k] = rest[k] != 0;
}

/* ---- exported functions --------------------------------------------------- */
int legal_actions(const int8_t *b, int player, const Rules *R, int32_t *out) {
    Move m[MAXMOVES];
    int n = gen_moves(b, player, R, m);
    for (int i = 0; i < n; i++) out[i] = action_of(m[i]);
    return n;
}
static Move decode(int a) { return (Move){(uint8_t)(a / 1331 * S + a % 1331 / 121), (uint8_t)(a % 121)}; }

/* Plays `action`; an illegal one loses, as in game.py. */
int play(int8_t *b, int player, int action, const Rules *R) {
    Move m = decode(action), moves[MAXMOVES];
    int n = gen_moves(b, player, R, moves);
    for (int i = 0; i < n; i++)
        if (moves[i].from == m.from && moves[i].to == m.to) return make(b, player, m, R);
    return player == 0 ? 2 : 1;
}

int winning_actions(const int8_t *b, int player, const Rules *R, int32_t *out) {
    Move m[16];
    int n = wins(b, player, R, m, 0);
    for (int i = 0; i < n; i++) out[i] = action_of(m[i]);
    return n;
}

/* Noise-free score of every legal move, as HeuristicAgent sees it: -inf if it loses on
   the spot. safe[i] says the opponent has no winning reply. */
int heuristic_scores(const int8_t *b, int player, const Rules *R, int32_t *actions, double *score, int8_t *safe) {
    Move m[MAXMOVES];
    int8_t t[N];
    int n = gen_moves(b, player, R, m);
    for (int i = 0; i < n; i++) {
        memcpy(t, b, N);
        int res = make(t, player, m[i], R), lost = res == (player == 0 ? 2 : 1);
        actions[i] = action_of(m[i]);
        score[i] = lost ? -INFINITY : potential_for(t, player, R);
        safe[i] = lost ? 0 : !wins(t, 1 - player, R, NULL, 1);
    }
    return n;
}

int heuristic_move(const int8_t *b, int player, const Rules *R, double epsilon, double noise, uint64_t *rng) {
    int32_t act[MAXMOVES], w[16];
    double score[MAXMOVES];
    int8_t safe[MAXMOVES];
    int n = heuristic_scores(b, player, R, act, score, safe);
    if (n == 0) return 0;
    if (epsilon > 0 && uniform(rng) < epsilon) return act[next_random(rng) % n];
    int k = winning_actions(b, player, R, w);
    if (k) return w[next_random(rng) % k];
    int best = -1, best_safe = 0;
    double top = -INFINITY;
    for (int i = 0; i < n; i++) {
        double v = score[i] + noise * uniform(rng);
        if (safe[i] > best_safe || (safe[i] == best_safe && v > top)) { best = i; top = v; best_safe = safe[i]; }
    }
    return best >= 0 ? act[best] : act[next_random(rng) % n];
}

/* Picks a move by looking `depth` moves ahead (depth 1 is the heuristic player's own
   horizon). Values within `noise` of the best are equally good; one is drawn at random.
   `budget` caps the positions searched. Returns the action; *value is its score. */
int search_move(const int8_t *b, int player, const Rules *R, int eval, int depth, double epsilon, double noise,
                int64_t budget, uint64_t *rng, double *value, int64_t *nodes) {
    Move m[MAXMOVES], w[16];
    Scored list[MAXMOVES];
    int8_t t[N];
    double val[MAXMOVES];
    int n = gen_moves(b, player, R, m);
    *value = 0; *nodes = 0;
    if (n == 0) { *value = -WIN; return 0; }
    if (epsilon > 0 && uniform(rng) < epsilon) return action_of(m[next_random(rng) % n]);
    int k = wins(b, player, R, w, 0);
    if (k) { *value = WIN; return action_of(w[next_random(rng) % k]); }
    Search q = {R, 0, budget, eval, player};
    for (int i = 0; i < n; i++) {
        memcpy(t, b, N);
        int res = make(t, player, m[i], R);
        if (res == player + 1) { *value = WIN; return action_of(m[i]); }
        list[i] = (Scored){m[i], res ? -WIN : potential_for(t, player, R)};
    }
    qsort(list, n, sizeof(Scored), by_key);
    double best = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (list[i].key == -WIN) { val[i] = -WIN; }
        else {
            memcpy(t, b, N);
            make(t, player, list[i].m, R);
            /* Leave room for `noise`, so near-equal moves get exact values too. */
            val[i] = -negamax(&q, t, 1 - player, depth - 1, 1, -INFINITY, -(best - noise - 1e-9));
        }
        if (val[i] > best) best = val[i];
    }
    int pick[MAXMOVES], c = 0;
    for (int i = 0; i < n; i++) if (val[i] >= best - (best > -WIN / 2 && best < WIN / 2 ? noise : 0)) pick[c++] = i;
    int choice = pick[next_random(rng) % c];
    *value = val[choice]; *nodes = q.nodes;
    return action_of(list[choice].m);
}
