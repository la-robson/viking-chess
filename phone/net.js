/*
 * The self-play network and its search, for the phone version of the Viking game.
 *
 * The network is the symmetric graph network of graph_net.py, as net.c runs it: a line of sight is
 * one lookup, an average along a line is a difference of running totals, and the rest is small matrix
 * products. The search is mcts.c for one game: Gumbel AlphaZero with sequential halving, wins and
 * losses that are certain, and the third repetition that loses for the defenders. The rules come from
 * engine.js. test_phone_net.py checks all of it against the Python and C versions.
 *
 *     const net = TaflNet.decode(model);             // a model from models/, written by export_models.py
 *     const search = new TaflNet.Search(net, board, side, rules, { simulations: 64, twice });
 *     while (search.step());                         // one network evaluation per step
 *     search.result();                               // {move, value, exact, moves, probs, evaluated}
 *
 * In a page, TaflNet.player() does this in a worker (this same file), so that the page never freezes.
 * Where there are no workers it searches on the page's own thread, a few milliseconds at a time.
 */
(function (root) {
  "use strict";
  const inNode = typeof module === "object" && module.exports;
  const inWorker = !inNode && typeof document === "undefined" && typeof importScripts === "function";
  if (inWorker) importScripts("engine.js");
  const T = inNode ? require("./engine.js") : root.Tafl;
  const { N, CELLS, THRONE, KING } = T;
  const RULE_INPUTS = 16;

  /* ---- the board as a graph ---- */
  // The square next to s in direction d (up, down, left, right), or CELLS off the board.
  const STEP = new Uint8Array(CELLS * 4);
  // Squares that a rotation or reflection can swap have the same number; SHARE is 1 / how many there are.
  const ORBIT = new Uint8Array(CELLS), SHARE = new Float64Array(CELLS);
  for (let s = 0; s < CELLS; s++) {
    const r = (s / N) | 0, c = s % N;
    STEP.set([r ? s - N : CELLS, r < N - 1 ? s + N : CELLS, c ? s - 1 : CELLS, c < N - 1 ? s + 1 : CELLS], s * 4);
    const a = Math.min(r, N - 1 - r), b = Math.min(c, N - 1 - c);
    ORBIT[s] = Math.min(a, b) * N + Math.max(a, b); // the first square of the group
  }
  const GROUPS = [...new Set(ORBIT)].sort((x, y) => x - y);
  for (let s = 0; s < CELLS; s++) ORBIT[s] = GROUPS.indexOf(ORBIT[s]);
  for (let s = 0; s < CELLS; s++) SHARE[s] = 1 / ORBIT.filter(g => g === ORBIT[s]).length;

  /** The rules as numbers for the network: rules_vector() in engine.c, after rule_config_from_phone() in game_log.py. */
  function rulesVector(rules) {
    const R = { ...T.DEFAULT_RULES, ...rules }, edge = R.edgeHostile;
    const king = { "4_way": 0, "2_way_always": 1, "2_way_outside_throne": 2 }[R.kingCapture];
    return Float32Array.from([
      king === 0, king === 1, king === 2, edge === "all" || edge === true, R.cornersHostile, edge === "all" || edge === true || edge === "king",
      R.thronePassable, R.kingArmed, false /* sandwich */, true /* beside the throne he needs all sides */, R.escape === "edge",
      R.encirclement, R.shieldwall, R.edgeFort, R.repetition === "defenders_lose", R.guardFalls,
    ], x => x ? 1 : 0);
  }

  /* ---- reading a model ---- */
  function fromBase64(text) {
    if (inNode) return new Uint8Array(Buffer.from(text, "base64"));
    const raw = atob(text), out = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
    return out;
  }
  function half(h) { // a 16-bit float
    const e = (h >> 10) & 31, f = h & 1023, v = e ? (1 + f / 1024) * 2 ** (e - 15) : f / 1024 * 2 ** -14;
    return h & 0x8000 ? -v : v;
  }
  /** Turns a model file's {name, shape, cScale, format, data} into a Network. */
  function decode(model) {
    const bytes = fromBase64(model.data), view = new DataView(bytes.buffer), size = { float16: 2, float32: 4 }[model.format];
    if (!size) throw new Error("Unknown model format " + model.format);
    let at = 0;
    const take = count => {
      const out = new Float32Array(count);
      for (let i = 0; i < count; i++, at += size) out[i] = size === 2 ? half(view.getUint16(at, true)) : view.getFloat32(at, true);
      return out;
    };
    const net = new Network(model, take);
    if (at !== bytes.length) throw new Error("The model file does not fit its shape");
    return net;
  }

  /* ---- small matrix routines ---- */
  /**
   * C (m x n) += A (m x k) * W' where W (n x k) holds one row of weights per output, as PyTorch keeps
   * them. Two rows and four outputs at a time, which is about the fastest that plain JavaScript gets. n is a multiple of 4.
   */
  function multiply(m, n, k, A, W, C) {
    for (let i = 0; i < m; i += 2) {
      const a0 = i * k, c0 = i * n;
      if (i + 1 === m) {
        for (let j = 0; j < n; j++) { let t = 0; for (let p = 0, w = j * k; p < k; p++) t += A[a0 + p] * W[w + p]; C[c0 + j] += t; }
        return;
      }
      const a1 = a0 + k, c1 = c0 + n;
      for (let j = 0; j < n; j += 4) {
        const w0 = j * k, w1 = w0 + k, w2 = w1 + k, w3 = w2 + k;
        let s0 = 0, s1 = 0, s2 = 0, s3 = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (let p = 0; p < k; p++) {
          const x = A[a0 + p], y = A[a1 + p], b0 = W[w0 + p], b1 = W[w1 + p], b2 = W[w2 + p], b3 = W[w3 + p];
          s0 += x * b0; s1 += x * b1; s2 += x * b2; s3 += x * b3;
          t0 += y * b0; t1 += y * b1; t2 += y * b2; t3 += y * b3;
        }
        C[c0 + j] += s0; C[c0 + j + 1] += s1; C[c0 + j + 2] += s2; C[c0 + j + 3] += s3;
        C[c1 + j] += t0; C[c1 + j + 1] += t1; C[c1 + j + 2] += t2; C[c1 + j + 3] += t3;
      }
    }
  }
  // C (m x n), set to the bias, before a product is added to it
  function fillRows(C, m, bias) { for (let i = 0, n = bias.length; i < m; i++) C.set(bias, i * n); }
  function layerNorm(x, y, C, w, b) {
    for (let i = 0; i < CELLS; i++) {
      const o = i * C;
      let mean = 0, spread = 0;
      for (let k = 0; k < C; k++) mean += x[o + k];
      mean /= C;
      for (let k = 0; k < C; k++) { const d = x[o + k] - mean; spread += d * d; }
      const inv = 1 / Math.sqrt(spread / C + 1e-5);
      for (let k = 0; k < C; k++) y[o + k] = (x[o + k] - mean) * inv * w[k] + b[k];
    }
  }

  /* ---- the network ---- */
  class Network {
    /** `take(count)` hands out the weights in the order that export_models.py writes them. */
    constructor(model, take) {
      const { channels: C, message: M, layers, dim: D, squeeze: K, hidden: H } = model.shape, G = GROUPS.length;
      Object.assign(this, { name: model.name, cScale: model.cScale, C, M, D, K, H });
      this.piece = take(8 * C); this.place = take(G * C);
      this.rules = take(C * RULE_INPUTS); this.goal = take(C); this.special = take(C);
      this.normW = take(C); this.normB = take(C);
      this.layers = Array.from({ length: layers }, () => ({
        normW: take(C), normB: take(C), message: take(M * C),
        axisW: take(C * 8 * M), axisB: take(C), ownW: take(C * C), ownB: take(C), outW: take(C * C), outB: take(C),
        midW: take(C * (2 * C + RULE_INPUTS)), midB: take(C), contextW: take(C * C), contextB: take(C),
      }));
      this.startW = take(D * C); this.startB = take(D); this.landW = take(D * C); this.landB = take(D);
      this.startBiasW = take(C); this.startBiasB = take(1); this.landBiasW = take(C); this.landBiasB = take(1);
      this.distance = take(N);
      this.squeezeW = take(K * C); this.squeezeB = take(K);
      this.hiddenW = take(H * K * G); this.hiddenB = take(H); this.valueW = take(H); this.valueB = take(1);
      // Room to work in. The messages have one more row, of zeros, for "nothing there".
      const room = (...shape) => new Float32Array(shape.reduce((x, y) => x * y, 1));
      Object.assign(this, {
        h: room(CELLS, C), x: room(CELLS, C), msg: room(CELLS + 1, M), column: room(CELLS, M), row: room(CELLS, M), pair: room(2 * CELLS, 8 * M),
        along: room(2 * CELLS, C), total: room(CELLS, C), all: room(2 * C + RULE_INPUTS), mid: room(C), context: room(C),
        start: room(CELLS, D), land: room(CELLS, D), squares: room(CELLS, K), pool: room(G * K), hid: room(H),
      });
    }

    /**
     * Scores the given moves (from*121+to, all legal) and the position, for `side` to move.
     * Fills `logits` and returns the value in [-1, 1]. `about` is rulesVector(rules).
     */
    evaluate(b, side, rules, about, moves, count, logits) {
      const { C, M, D, K, H, h, x, total } = this, king = T.kingSquare(b);
      this.look(b);
      const base = new Float32Array(C);
      for (let i = 0; i < RULE_INPUTS; i++) if (about[i]) for (let k = 0; k < C; k++) base[k] += this.rules[k * RULE_INPUTS + i];
      for (let s = 0; s < CELLS; s++) {
        const o = s * C, p = (b[s] + 4 * side) * C, q = ORBIT[s] * C, goal = T.isGoal(s, rules) ? 1 : 0, special = T.isRestricted(s, rules) ? 1 : 0;
        for (let k = 0; k < C; k++) h[o + k] = this.piece[p + k] + this.place[q + k] + base[k] + goal * this.goal[k] + special * this.special[k];
      }
      for (const w of this.layers) {
        layerNorm(h, x, C, w.normW, w.normB);
        this.gather(w);
        fillRows(total, CELLS, w.ownB);
        multiply(CELLS, C, C, x, w.ownW, total);
        const { along, all, mid, context } = this;
        fillRows(along, 2 * CELLS, w.axisB);
        multiply(2 * CELLS, C, 8 * M, this.pair, w.axisW, along);
        // what every square hears about the whole board, the king and the rules
        all.fill(0);
        for (let s = 0; s < CELLS; s++) for (let k = 0, o = s * C; k < C; k++) all[k] += x[o + k];
        for (let k = 0; k < C; k++) { all[k] /= CELLS; all[C + k] = king >= 0 ? x[king * C + k] : 0; }
        all.set(about, 2 * C);
        mid.set(w.midB); multiply(1, C, 2 * C + RULE_INPUTS, all, w.midW, mid);
        for (let k = 0; k < C; k++) if (mid[k] < 0) mid[k] = 0;
        context.set(w.contextB); multiply(1, C, C, mid, w.contextW, context);
        for (let s = 0; s < CELLS; s++) {
          const o = s * C, a = 2 * o, c = a + C;
          for (let k = 0; k < C; k++) {
            const p = along[a + k], q = along[c + k], t = total[o + k] + (p > 0 ? p : 0) + (q > 0 ? q : 0) + context[k];
            total[o + k] = t > 0 ? t : 0;
            h[o + k] += w.outB[k];
          }
        }
        multiply(CELLS, C, C, total, w.outW, h);
      }
      layerNorm(h, x, C, this.normW, this.normB);

      // A move is an edge: its score comes from the squares it joins, and how far apart they are.
      const { start, land, distance } = this, scale = 1 / Math.sqrt(D);
      fillRows(start, CELLS, this.startB); multiply(CELLS, D, C, x, this.startW, start);
      fillRows(land, CELLS, this.landB); multiply(CELLS, D, C, x, this.landW, land);
      const bias = (s, w, b0) => { let t = b0[0]; for (let k = 0, o = s * C; k < C; k++) t += x[o + k] * w[k]; return t; };
      let last = -1, first = 0;
      for (let i = 0; i < count; i++) {
        const from = (moves[i] / CELLS) | 0, to = moves[i] % CELLS;
        if (from !== last) { first = bias(from, this.startBiasW, this.startBiasB); last = from; }
        let dot = 0;
        for (let k = 0, p = from * D, q = to * D; k < D; k++) dot += start[p + k] * land[q + k];
        const gap = Math.abs(from - to);
        logits[i] = dot * scale + first + bias(to, this.landBiasW, this.landBiasB) + distance[gap >= N ? gap / N : gap];
      }

      // The value, from averages over groups of squares that a rotation or reflection can swap.
      const { squares, pool, hid } = this;
      fillRows(squares, CELLS, this.squeezeB); multiply(CELLS, K, C, x, this.squeezeW, squares);
      pool.fill(0);
      for (let s = 0; s < CELLS; s++) for (let k = 0, o = ORBIT[s] * K; k < K; k++) { const v = squares[s * K + k]; if (v > 0) pool[o + k] += v * SHARE[s]; }
      hid.set(this.hiddenB); multiply(1, H, pool.length, pool, this.hiddenW, hid);
      let value = this.valueB[0];
      for (let k = 0; k < H; k++) if (hid[k] > 0) value += hid[k] * this.valueW[k];
      return Math.tanh(value);
    }

    /** From every square, in each direction: the first piece in sight, the last empty square before it, and the weights that go with them. */
    look(b) {
      for (let d = 0; d < 4; d++) for (let i = 0; i < CELLS; i++) {
        const s = d & 1 ? CELLS - 1 - i : i, next = STEP[s * 4 + d], o = s * 4 + d; // the neighbour comes first
        if (next === CELLS || b[next]) { SIGHT[o] = next; LAST[o] = s; EMPTIES[o] = 0; } // (CELLS: nothing but the edge)
        else { SIGHT[o] = SIGHT[next * 4 + d]; LAST[o] = LAST[next * 4 + d]; EMPTIES[o] = EMPTIES[next * 4 + d] + 1; }
        NEAR[o] = SIGHT[o] === CELLS ? 0 : 1 / (EMPTIES[o] + 1);
        INVERSE[o] = 1 / (EMPTIES[o] || 1);
      }
    }

    /**
     * The messages every square receives along its column and its row: from its neighbours, from the first
     * pieces in sight (as they are, and weighted by nearness), and the average of the empty squares before
     * them. The two directions of a line are combined by sum and product, which ignore which is which.
     */
    gather(w) {
      const { C, M, x, msg, column, row, pair } = this;
      msg.fill(0); multiply(CELLS, M, C, x, w.message, msg);
      for (let s = 0; s < CELLS; s++) for (let k = 0, o = s * M; k < M; k++) { // running totals
        column[o + k] = msg[o + k] + (s >= N ? column[o - N * M + k] : 0);
        row[o + k] = msg[o + k] + (s % N ? row[o - M + k] : 0);
      }
      for (let s = 0; s < CELLS; s++) for (let axis = 0; axis < 2; axis++) {
        const o = (2 * s + axis) * 8 * M, d = s * 4 + 2 * axis, e = d + 1, sums = axis ? row : column;
        const stepA = STEP[d] * M, stepB = STEP[e] * M, seenA = SIGHT[d] * M, seenB = SIGHT[e] * M, endA = LAST[d] * M, endB = LAST[e] * M, here = s * M;
        const nearA = NEAR[d], nearB = NEAR[e], invA = INVERSE[d], invB = INVERSE[e];
        for (let k = 0; k < M; k++) {
          const p0 = msg[stepA + k], q0 = msg[stepB + k], p1 = msg[seenA + k], q1 = msg[seenB + k], p2 = p1 * nearA, q2 = q1 * nearB;
          const p3 = (sums[here + k] - msg[here + k] - sums[endA + k] + msg[endA + k]) * invA, q3 = (sums[endB + k] - sums[here + k]) * invB;
          pair[o + k] = p0 + q0; pair[o + M + k] = p1 + q1; pair[o + 2 * M + k] = p2 + q2; pair[o + 3 * M + k] = p3 + q3;
          pair[o + 4 * M + k] = p0 * q0; pair[o + 5 * M + k] = p1 * q1; pair[o + 6 * M + k] = p2 * q2; pair[o + 7 * M + k] = p3 * q3;
        }
      }
    }
  }
  // Filled by look()
  const SIGHT = new Uint8Array(CELLS * 4), LAST = new Uint8Array(CELLS * 4), EMPTIES = new Uint8Array(CELLS * 4);
  const NEAR = new Float32Array(CELLS * 4), INVERSE = new Float32Array(CELLS * 4);

  /* ---- the search ---- */
  const LMAX = 320, MAXDEPTH = 128; // as in mcts.c
  const C_VISIT = 50;

  // Which visit count each root simulation should top up, for sequential halving.
  function halving(moves, sims) {
    const out = [];
    if (moves <= 1) { for (let i = 0; i < sims; i++) out.push(i); return out; }
    const visits = new Int32Array(moves), rounds = Math.ceil(Math.log2(moves));
    for (let left = moves; out.length < sims; left = Math.max(2, left >> 1)) {
      const extra = Math.max(1, Math.floor(sims / (rounds * left)));
      for (let e = 0; e < extra; e++) for (let i = 0; i < left && out.length < sims; i++) out.push(visits[i]++);
    }
    return out;
  }

  class Search {
    /**
     * One move's search. `twice` holds the positions that have come up twice (from T.repetition), and
     * `noise` scales the Gumbel noise: 0 for best play, 1 to vary the moves among the good ones.
     */
    constructor(net, board, side, rules, { simulations = 64, considered = 16, noise = 0, twice = null, rng = Math.random } = {}) {
      Object.assign(this, { net, rules, twice: twice && twice.size ? twice : null, rng, about: rulesVector(rules), evaluated: 0, done: 0, path: [], picks: [] });
      this.root = this.addNode(Int8Array.from(board), side);
      const n = this.root.moves.length;
      this.sims = n === 1 ? 1 : Math.min(simulations, 1024);
      this.gumbel = Float32Array.from({ length: n }, () => noise ? -noise * Math.log(-Math.log(Math.max(rng(), 1e-12))) : 0);
      this.schedule = halving(Math.min(n, considered), this.sims);
    }

    /** Plays m on b, reads off the result for the side that moved (1 won, -1 lost, 0 the game goes on), and gives it to `then`. */
    after(b, m, side, then) {
      const u = T.play(b, m, this.rules);
      const winner = u.win >= 0 ? u.win : this.twice && T.isThird(b, 1 - side, this.twice) ? 0 : -1;
      const out = then(winner < 0 ? 0 : winner === side ? 1 : -1);
      T.unplay(b, u);
      return out;
    }

    /** A position, with what can be known without the network. Moves that let the other side win at once are left out. */
    addNode(b, side) {
      const node = { b, side, exact: 0, expanded: false, visits: 0, value: 0, moves: [], children: [], childExact: null, childVisits: null, childTotal: null, logits: null };
      const settled = exact => { node.exact = node.value = exact; node.moves = []; return node; };
      if (T.quickWin(b, side, this.rules) >= 0) return settled(1);
      for (const m of T.legalMoves(b, side, this.rules).slice(0, LMAX)) {
        const r = this.after(b, m, side, r => r || (T.quickWin(b, 1 - side, this.rules) >= 0 ? -1 : 0));
        if (r === 1) return settled(1); // a ring, a fort or a repetition
        if (r === 0) node.moves.push(m);
      }
      const n = node.moves.length;
      if (!n) return settled(-1);
      node.children = new Array(n).fill(null);
      node.childExact = new Int8Array(n); node.childVisits = new Int32Array(n); node.childTotal = new Float32Array(n); node.logits = new Float32Array(n);
      return node;
    }

    /** Goes on until the network has been asked once. Returns false when the search is finished. */
    step() {
      const leaf = this.descend();
      if (!leaf) return false;
      leaf.value = this.net.evaluate(leaf.b, leaf.side, this.rules, this.about, leaf.moves, leaf.moves.length, leaf.logits);
      leaf.expanded = true;
      this.evaluated++;
      if (leaf === this.root) leaf.visits = 1; else this.backup(leaf.value);
      return true;
    }

    // Runs simulations until one ends at a position that needs the network; null if none is left.
    descend() {
      const { root, path, picks } = this;
      if (!root.expanded && !root.exact) return root;
      while (this.done < this.sims && !root.exact) {
        let node = root;
        path.length = picks.length = 0;
        for (;;) {
          path.push(node);
          if (node.exact || !node.expanded || path.length === MAXDEPTH) break;
          const i = this.choose(node);
          picks.push(i);
          if (!node.children[i]) {
            const b = node.b.slice();
            T.play(b, node.moves[i], this.rules);
            node.children[i] = this.addNode(b, 1 - node.side);
          }
          node = node.children[i];
        }
        if (node.exact) this.backup(node.exact);
        else if (node.expanded) this.backup(node.value);
        else return node;
      }
      return null;
    }

    /**
     * The improved policy of a position: softmax(logit + s * Q), with unvisited moves given a value mixed
     * from the network's and the visited ones'. Returns {score, prob, most}.
     */
    improved(node) {
      const { logits, childVisits: visits, childTotal: totals, childExact } = node, n = logits.length;
      const score = new Float32Array(n), prob = new Float32Array(n);
      let top = -Infinity, seen = 0, weighted = 0, total = 0, most = 0, sum = 0;
      for (let i = 0; i < n; i++) if (logits[i] > top) top = logits[i];
      for (let i = 0; i < n; i++) if (visits[i]) {
        const p = Math.exp(logits[i] - top);
        seen += p; weighted += p * totals[i] / visits[i]; total += visits[i];
        if (visits[i] > most) most = visits[i];
      }
      const mix = total ? (node.value + total * weighted / seen) / (1 + total) : node.value, scale = (C_VISIT + most) * this.net.cScale;
      top = -Infinity;
      for (let i = 0; i < n; i++) {
        const q = childExact[i] ? -childExact[i] : visits[i] ? totals[i] / visits[i] : mix;
        score[i] = logits[i] + scale * (q + 1) * 0.5 - (childExact[i] === 1 ? 1000 : 0); // 1: known to lose
        if (score[i] > top) top = score[i];
      }
      for (let i = 0; i < n; i++) sum += prob[i] = Math.exp(score[i] - top);
      for (let i = 0; i < n; i++) prob[i] /= sum;
      return { score, prob, most };
    }

    choose(node) {
      const { score, prob } = this.improved(node), { childVisits: visits, childExact } = node, n = score.length;
      let best = -Infinity, pick = 0;
      if (node === this.root) {
        const want = this.schedule[this.done];
        for (let pass = 0; pass < 2 && best === -Infinity; pass++) for (let i = 0; i < n; i++) {
          if (!pass && (visits[i] !== want || childExact[i] === 1)) continue; // a refuted move is not worth another look
          const v = this.gumbel[i] + score[i];
          if (v > best) { best = v; pick = i; }
        }
        return pick;
      }
      let total = 0;
      for (let i = 0; i < n; i++) total += visits[i];
      for (let i = 0; i < n; i++) { const v = prob[i] - visits[i] / (1 + total); if (v > best) { best = v; pick = i; } }
      return pick;
    }

    // Sends a result up the path. `value` is for the player to move in its last position.
    backup(value) {
      const { path, picks } = this;
      let exact = path[path.length - 1].exact;
      for (let d = path.length - 1; d >= 0; d--) {
        path[d].visits++;
        if (!d) break;
        const up = path[d - 1], i = picks[d - 1];
        value = -value;
        up.childVisits[i]++; up.childTotal[i] += value;
        if (!exact) continue;
        up.childExact[i] = exact;
        exact = 0;
        if (up.childExact[i] === -1) up.exact = exact = value = 1;
        else if (up.childExact.every(x => x === 1)) up.exact = exact = value = -1;
      }
      this.done++;
    }

    /** The outcome: the move to play (-1 if there is none), the position's value, exact (+1 or -1 if the result is certain) and the improved policy. */
    result() {
      const { root, evaluated } = this;
      if (root.exact && !root.expanded) { // decided at once: any winning move, or any move at all
        let moves = T.legalMoves(root.b, root.side, this.rules);
        if (root.exact === 1) moves = moves.filter(m => this.after(root.b, m, root.side, r => r === 1));
        return { move: moves.length ? moves[(this.rng() * moves.length) | 0] : -1, value: root.exact, exact: root.exact, moves, probs: moves.map(() => 1 / moves.length), evaluated };
      }
      const { score, prob, most } = this.improved(root), { childVisits: visits, childTotal: totals, childExact } = root;
      let best = -Infinity, pick = 0, total = root.value, count = 1;
      for (let i = 0; i < score.length; i++) {
        total += totals[i]; count += visits[i];
        const v = this.gumbel[i] + score[i] + (visits[i] === most ? 1e4 : 0) + (childExact[i] === -1 ? 1e6 : childExact[i] === 1 ? -1e5 : 0);
        if (v > best) { best = v; pick = i; }
      }
      return { move: root.moves[pick], value: root.exact || total / count, exact: root.exact, moves: root.moves, probs: prob, evaluated };
    }
  }

  /* ---- playing in a page ---- */
  const wait = ms => new Promise(done => setTimeout(done, ms));
  /** Runs a search `slice` milliseconds at a time, so that its thread can do other things. Gives null if `stopped()`. */
  async function run(search, slice, stopped) {
    for (;;) {
      const until = performance.now() + slice;
      while (performance.now() < until) if (!search.step()) return search.result();
      await wait(0);
      if (stopped()) return null;
    }
  }
  const newSearch = (net, { board, side, rules, simulations, noise, twice }) => new Search(net, board, side, rules, { simulations, noise, twice });

  if (inWorker) {
    let net = null, latest = 0;
    root.onmessage = async ({ data }) => {
      const { id, model, job } = data; // no job: only stop
      latest = id;
      try {
        if (model) net = decode(model);
        const answer = job ? await run(newSearch(net, job), 40, () => latest !== id) : null;
        root.postMessage({ id, answer });
      } catch (e) { root.postMessage({ id, error: String(e && e.message || e) }); }
    };
    root.postMessage({ ready: true });
  }

  const HERE = !inNode && !inWorker && document.currentScript?.src || "";
  /**
   * Plays with one network at a time:
   *   load(version)        fetches a version from models/index.js, unless it is the one already here
   *   think(version, job)  answers with the search's result(), or null if a newer request or stop() came in between.
   *                        job: {board, side, rules, simulations, noise, twice}
   *   stop()               drops whatever it is thinking about
   * The first two throw if the network cannot be read. `where` becomes "worker" or "page".
   */
  function player({ worker: wanted = true } = {}) {
    let worker = null, model = null, fetching = null, sent = null, local = null, latest = 0;
    const waiting = new Map(); // requests the worker has not answered yet
    const settle = (id, how, x) => { const w = waiting.get(id); waiting.delete(id); w?.[how](x); };
    const self = { where: null, loaded: id => model?.name === id, load, think, stop };

    // Does the worker start? It says so itself; if it cannot, or says nothing, the page's own thread does the work.
    const started = new Promise(done => {
      if (!wanted || !HERE) { done(false); return; }
      setTimeout(done, 6000, false);
      try {
        worker = new Worker(HERE);
        worker.onmessage = ({ data }) => {
          if (data.ready) done(true);
          else if (data.error) { sent = null; settle(data.id, "bad", new Error(data.error)); }
          else settle(data.id, "ok", data.answer);
        };
        worker.onerror = e => { e.preventDefault(); done(false); };
      } catch { done(false); }
    }).then(ok => {
      self.where = ok ? "worker" : "page";
      if (!ok) { worker?.terminate(); worker = null; }
    });

    function load(version) {
      if (model?.name === version.id) return Promise.resolve(model);
      if (fetching?.id !== version.id) {
        const mine = fetching = { id: version.id, promise: fetchModel(version).then(m => model = m).finally(() => { if (fetching === mine) fetching = null; }) };
      }
      return fetching.promise;
    }
    async function think(version, job) {
      const id = ++latest, stale = () => latest !== id;
      const wantedModel = await load(version);
      await started;
      if (stale()) return null;
      if (worker) return new Promise((ok, bad) => {
        waiting.set(id, { ok, bad });
        worker.postMessage({ id, model: sent === wantedModel ? null : wantedModel, job });
        sent = wantedModel;
      });
      if (local?.name !== wantedModel.name) local = decode(wantedModel);
      return run(newSearch(local, job), 12, stale);
    }
    function stop() { latest++; worker?.postMessage({ id: latest }); }
    return self;
  }
  // A model file is a script that leaves the model in TaflModels, which works wherever the page itself does.
  function fetchModel(version) {
    return new Promise((ok, bad) => {
      const tag = document.createElement("script");
      tag.src = new URL("models/" + version.file, HERE || document.baseURI).href;
      tag.onload = tag.onerror = () => {
        tag.remove();
        const model = root.TaflModels?.[version.id];
        if (!model) { bad(new Error("Could not load " + version.file)); return; }
        delete root.TaflModels[version.id]; // only the one in use is kept
        ok(model);
      };
      document.head.append(tag);
    });
  }

  const api = { decode, rulesVector, Search, run, player, ORBIT };
  if (inNode) module.exports = api;
  else root.TaflNet = api;
})(typeof self !== "undefined" ? self : this);
