/*
 * Hnefatafl (11x11) rules engine and heuristic player for the phone version of the Viking game.
 *
 * Board: Int8Array(121), index = r * 11 + c, row 0 at the top.
 * Cell codes match the Python HnefataflEnv: 0 empty, 1 attacker, 2 defender, 3 king.
 * Sides match obs["current_player"]: 0 attacker (moves first), 1 defender.
 * Action index matches the Python env: r1*11**3 + c1*11**2 + r2*11 + c2 == from * 121 + to.
 *
 * Rules are plain objects. PRESETS holds the complete rule sets offered to players; they are the
 * ones in rules.py, and test_phone_rules.py checks this file against engine.c move by move.
 *   - pieces slide like rooks; only the king may stop on the throne, or on a corner when corners are
 *     the goal (with edge escape the corners are ordinary squares);
 *   - a piece is captured between two enemies, or between an enemy and a hostile square: the empty
 *     throne, an empty corner (cornersHostile), or the board edge (edgeHostile). Only the side that
 *     moves captures, so stepping between two enemies is safe;
 *   - king: "2_way_outside_throne" is 2 sides in the open, the 3 free sides beside the throne and 4 on
 *     it; "4_way" is all four sides, where the empty throne counts as one;
 *   - the defenders win when the king reaches his goal (escape), or in an unbreakable fort on the edge
 *     (edgeFort); the attackers win by capturing the king, by a closed ring around him and every
 *     defender (encirclement), or when a position comes up for the third time (repetition);
 *   - shieldwall: a row of two or more along the edge can be captured together;
 *   - a side with no legal move loses; maxPlies plies is a draw.
 *
 * Games saved before 22 December 2026 have rules without the newer keys and without "preset". Such an
 * object plays exactly as it did then (DEFAULT_RULES).
 */
(function (root) {
  "use strict";
  const N = 11, CELLS = 121, THRONE = 60;
  const CORNERS = [0, 10, 110, 120];
  const EMPTY = 0, ATT = 1, DEF = 2, KING = 3;
  const DR = [-1, 1, 0, 0], DC = [0, 0, -1, 1];
  const WIN = 1000;

  // What a rules object without the newer keys means: the first version of this game.
  const DEFAULT_RULES = {
    kingCapture: "2_way_outside_throne", // or "4_way"
    edgeHostile: "king", // "all": the board edge captures any piece; "king": only the king; "none"
    cornersHostile: true,
    thronePassable: false, // can other pieces slide through the empty throne?
    kingArmed: true,       // does the king help capture attackers?
    maxPlies: 500,
  };
  // The complete rule sets of rules.py, under the same names.
  const PRESETS = {
    historical: {
      preset: "historical", escape: "edge", kingCapture: "2_way_outside_throne", edgeHostile: "none", cornersHostile: false,
      thronePassable: false, kingArmed: true, encirclement: true, shieldwall: false, edgeFort: false,
      repetition: "defenders_lose", guardFalls: true, maxPlies: 500,
    },
    copenhagen: {
      preset: "copenhagen", escape: "corner", kingCapture: "4_way", edgeHostile: "none", cornersHostile: true,
      thronePassable: true, kingArmed: true, encirclement: true, shieldwall: true, edgeFort: true,
      repetition: "defenders_lose", guardFalls: false, maxPlies: 500,
    },
    old_phone: {
      preset: "old_phone", escape: "corner", ...DEFAULT_RULES, encirclement: false, shieldwall: false, edgeFort: false,
      repetition: "allowed", guardFalls: false,
    },
  };

  const isCorner = i => i === 0 || i === 10 || i === 110 || i === 120;
  const onEdge = i => i < N || i >= CELLS - N || i % N === 0 || i % N === N - 1;
  // Only the king may stop here; empty, these squares can be hostile.
  const isRestricted = (i, rules) => i === THRONE || (isCorner(i) && rules?.escape !== "edge");
  // Where the king wins.
  const isGoal = (i, rules) => rules?.escape === "edge" ? onEdge(i) : isCorner(i);
  const rc = i => [Math.floor(i / N), i % N];
  // neighbour of i in direction d, or -1 off the board
  const NB = new Int16Array(CELLS * 4);
  for (let i = 0; i < CELLS; i++) {
    const [r, c] = rc(i);
    for (let d = 0; d < 4; d++) {
      const rr = r + DR[d], cc = c + DC[d];
      NB[i * 4 + d] = rr < 0 || rr >= N || cc < 0 || cc >= N ? -1 : rr * N + cc;
    }
  }
  const nb = (i, d) => NB[i * 4 + d];
  const OPP = [1, 0, 3, 2];
  const ADJ_THRONE = [49, 71, 59, 61];

  function startBoard() {
    const b = new Int8Array(CELLS);
    const put = (r, c, v) => { b[r * N + c] = v; };
    for (let k = 3; k <= 7; k++) { put(0, k, ATT); put(10, k, ATT); put(k, 0, ATT); put(k, 10, ATT); }
    put(1, 5, ATT); put(9, 5, ATT); put(5, 1, ATT); put(5, 9, ATT);
    for (const [r, c] of [[3, 5], [4, 4], [4, 5], [4, 6], [5, 3], [5, 4], [5, 6], [5, 7], [6, 4], [6, 5], [6, 6], [7, 5]]) put(r, c, DEF);
    put(5, 5, KING);
    return b;
  }

  const owns = (side, v) => side === 0 ? v === ATT : v === DEF || v === KING;
  const sideOf = v => v === ATT ? 0 : v === DEF || v === KING ? 1 : -1;

  function legalMoves(b, side, rules) {
    const out = [];
    for (let i = 0; i < CELLS; i++) {
      const v = b[i];
      if (!owns(side, v)) continue;
      for (let d = 0; d < 4; d++) {
        let j = nb(i, d);
        while (j >= 0 && b[j] === EMPTY) {
          if (v !== KING && isRestricted(j, rules)) {
            if (j === THRONE && rules.thronePassable) { j = nb(j, d); continue; }
            break;
          }
          out.push(i * CELLS + j);
          j = nb(j, d);
        }
      }
    }
    return out;
  }

  function hasAnyMove(b, side, rules) {
    for (let i = 0; i < CELLS; i++) {
      const v = b[i];
      if (!owns(side, v)) continue;
      for (let d = 0; d < 4; d++) {
        let j = nb(i, d);
        while (j >= 0 && b[j] === EMPTY) {
          if (v !== KING && isRestricted(j, rules)) {
            if (j === THRONE && rules.thronePassable) { j = nb(j, d); continue; }
            break;
          }
          return true;
        }
      }
    }
    return false;
  }

  // Is cell f (or off-board when f < 0) a capturing partner against an enemy piece of value v,
  // for a mover of `side`?
  function partner(b, f, side, v, rules) {
    if (f < 0) return rules.edgeHostile === "all" || rules.edgeHostile === true;
    const w = b[f];
    if (side === 0 && w === ATT) return true;
    if (side === 1 && (w === DEF || (w === KING && rules.kingArmed))) return true;
    if (w === EMPTY && isCorner(f)) return rules.cornersHostile && isRestricted(f, rules);
    // The king is held on his throne and v is his last guard (Linnaeus, rule 10).
    if (f === THRONE && w === KING && side === 0 && rules.guardFalls) return ADJ_THRONE.filter(s => b[s] === ATT).length === 3;
    if (f === THRONE) return w === EMPTY || (w === KING && v === ATT && !rules.preset);
    return false;
  }

  // Hostile to the king: attackers, the empty throne, corners, the edge (as configured).
  function kingHostile(b, f, rules) {
    if (f < 0) return rules.edgeHostile === "all" || rules.edgeHostile === "king" || rules.edgeHostile === true;
    if (b[f] === ATT) return true;
    if (f === THRONE) return b[f] === EMPTY;
    if (isCorner(f)) return rules.cornersHostile && b[f] === EMPTY && isRestricted(f, rules);
    return false;
  }

  function kingCapturedBy(b, k, s, rules) {
    // s: square the attacker just moved to (adjacent to the king at k)
    const all4 = () => { for (let d = 0; d < 4; d++) if (!kingHostile(b, nb(k, d), rules)) return false; return true; };
    if (rules.kingCapture === "4_way") return all4();
    if (k === THRONE) { for (let d = 0; d < 4; d++) if (b[nb(k, d)] !== ATT) return false; return true; }
    if (ADJ_THRONE.includes(k)) return all4();
    for (let d = 0; d < 4; d++) if (nb(k, d) === s) return kingHostile(b, nb(k, OPP[d]), rules);
    return false;
  }

  // Squares already visited in a flood fill, and the squares still to visit.
  const seen = new Int32Array(CELLS), stack = new Int16Array(CELLS * 4);
  let stamp = 0;

  // Have the attackers closed a ring? Nobody inside could walk to the edge, even through their own side.
  function encircled(b) {
    const k = kingSquare(b);
    if (k < 0) return false;
    let n = 0;
    seen[k] = ++stamp; stack[n++] = k;
    while (n) { // usually ends at once: the king's area touches the edge
      const s = stack[--n];
      if (onEdge(s)) return false;
      for (let d = 0; d < 4; d++) { const t = nb(s, d); if (seen[t] !== stamp && b[t] !== ATT) { seen[t] = stamp; stack[n++] = t; } }
    }
    stamp++;
    for (let s = 0; s < CELLS; s++) if (onEdge(s) && b[s] !== ATT) { seen[s] = stamp; stack[n++] = s; }
    while (n) {
      const s = stack[--n];
      if (b[s] === DEF) return false;
      for (let d = 0; d < 4; d++) { const t = nb(s, d); if (t >= 0 && seen[t] !== stamp && b[t] !== ATT) { seen[t] = stamp; stack[n++] = t; } }
    }
    return true;
  }

  // Is the king safe for good in a fort on the edge? Suppose the attackers could stand on every square
  // outside. Defenders who could then be captured are removed, again and again; the fort stands if the
  // king can still move inside and no attacker is in there with him.
  function edgeFort(b, rules) {
    const k = kingSquare(b);
    if (k < 0 || !onEdge(k)) return false;
    const solid = new Uint8Array(CELLS);
    for (let s = 0; s < CELLS; s++) solid[s] = b[s] === DEF ? 1 : 0;
    const open = t => t >= 0 && !solid[t] && seen[t] !== stamp; // an attacker, or a corner, could stand here
    for (;;) {
      let n = 0, room = false, fell = false;
      seen[k] = ++stamp; stack[n++] = k;
      while (n) {
        const s = stack[--n];
        if (b[s] === ATT) return false;
        for (let d = 0; d < 4; d++) {
          const t = nb(s, d);
          if (t < 0 || seen[t] === stamp || solid[t] || (t !== THRONE && isRestricted(t, rules))) continue;
          if (s === k && b[t] === EMPTY) room = true;
          seen[t] = stamp; stack[n++] = t;
        }
      }
      if (!room) return false;
      for (let s = 0; s < CELLS; s++) {
        if (!solid[s]) continue;
        let gone = (open(nb(s, 0)) && open(nb(s, 1))) || (open(nb(s, 2)) && open(nb(s, 3)));
        if (!gone && rules.shieldwall && onEdge(s)) for (let d = 0; d < 4 && !gone; d += 2) {
          // a row of two or more on the edge, open in front and at both ends
          const out = nb(s, 2 - d) < 0 ? 3 - d : nb(s, 3 - d) < 0 ? 2 - d : -1; // the way in from the edge
          if (out < 0) continue;
          let a = s, z = s, len = 1, faced = true;
          while (nb(a, d) >= 0 && solid[nb(a, d)]) a = nb(a, d);
          while (nb(z, d + 1) >= 0 && solid[nb(z, d + 1)]) z = nb(z, d + 1);
          for (let t = a; ; t = nb(t, d + 1), len++) { faced = faced && open(nb(t, out)); if (t === z) break; }
          gone = len >= 2 && faced && open(nb(a, d)) && open(nb(z, d + 1));
        }
        if (gone) { solid[s] = 0; fell = true; }
      }
      if (!fell) return true;
    }
  }

  // Shieldwall: a piece that lands on the edge and, with a friend or a hostile corner at the far end,
  // brackets a row of two or more enemies, each with a piece of the mover's side in front of it,
  // captures the row. A king in the row is not captured. Adds to caps; says whether it took anything.
  function shieldwall(b, side, to, rules, caps) {
    if (!onEdge(to)) return false;
    const mine = t => side === 0 ? b[t] === ATT : b[t] === DEF || (b[t] === KING && !!rules.kingArmed);
    let took = false;
    for (let d = 0; d < 4; d++) {
      let inwards = -1;
      for (let e = 0; e < 4; e++) if ((e >> 1) !== (d >> 1) && nb(to, e) < 0) inwards = OPP[e];
      if (inwards < 0) continue;
      const row = [];
      let t = nb(to, d);
      while (t >= 0 && b[t] !== EMPTY && !owns(side, b[t]) && mine(nb(t, inwards))) { row.push(t); t = nb(t, d); }
      const corner = t >= 0 && b[t] === EMPTY && isCorner(t) && isRestricted(t, rules) && rules.cornersHostile;
      if (row.length < 2 || t < 0 || !(mine(t) || corner)) continue;
      for (const s of row) if (b[s] !== KING) { caps.push([s, b[s]]); b[s] = EMPTY; took = true; }
    }
    return took;
  }

  /**
   * Plays move m (from*121+to) on b. Returns an undo record {m, v, caps: [[idx, val]...], wall, win: -1|0|1, how}.
   * `wall` says that a shieldwall captured; `how` is "captured", "ring", "escaped" or "fort" when the move wins.
   * The repetition rule needs the game's history and is not looked at here: see repetition().
   */
  function play(b, m, rules) {
    const from = (m / CELLS) | 0, to = m % CELLS;
    const v = b[from];
    const side = sideOf(v);
    b[to] = v; b[from] = EMPTY;
    const caps = [];
    let win = -1, how = "", wall = false;
    if (v === KING && isGoal(to, rules)) { win = 1; how = "escaped"; }
    // An unarmed king captures nothing. (In games saved without a preset he did when he moved.)
    if (v !== KING || rules.kingArmed || !rules.preset) {
      for (let d = 0; d < 4; d++) {
        const n = nb(to, d);
        if (n < 0) continue;
        const w = b[n];
        if (w === EMPTY || owns(side, w)) continue;
        if (w === KING) {
          if (kingCapturedBy(b, n, to, rules)) { win = 0; how = "captured"; caps.push([n, w]); }
          continue;
        }
        if (partner(b, nb(n, d), side, w, rules)) caps.push([n, w]);
      }
      for (const [n] of caps) b[n] = EMPTY;
      if (rules.shieldwall) wall = shieldwall(b, side, to, rules, caps);
    }
    if (win < 0 && side === 0 && rules.encirclement && encircled(b)) { win = 0; how = "ring"; }
    if (win < 0 && side === 1 && rules.edgeFort && rules.escape !== "edge" && edgeFort(b, rules)) { win = 1; how = "fort"; }
    return { m, v, caps, wall, win, how };
  }

  function unplay(b, u) {
    const from = (u.m / CELLS) | 0, to = u.m % CELLS;
    b[from] = u.v; b[to] = EMPTY;
    for (const [n, w] of u.caps) b[n] = w;
  }

  function kingSquare(b) { for (let i = 0; i < CELLS; i++) if (b[i] === KING) return i; return -1; }

  /* ---- repetition: the third time a position comes up, the defenders lose ---- */
  const positionKey = (b, stm) => String.fromCharCode(...b) + stm;

  /**
   * Looks back over a game. `count` says how often the position after its last move has come up, and
   * `twice` holds the positions that have come up twice (or more), which nobody defending may bring about
   * again. The players and the coach take `twice`; where repetition is allowed it stays empty.
   */
  function repetition(moves, rules) {
    const twice = new Set();
    if (rules.repetition !== "defenders_lose") return { count: 1, twice };
    const b = startBoard(), times = new Map([[positionKey(b, 0), 1]]);
    let count = 1, stm = 0;
    for (const m of moves) {
      play(b, m, rules);
      stm = 1 - stm;
      const key = positionKey(b, stm);
      count = (times.get(key) || 0) + 1;
      times.set(key, count);
      if (count >= 2) twice.add(key);
    }
    return { count, twice };
  }
  // Is this position (just reached, with stm to move) one that has already come up twice?
  const isThird = (b, stm, twice) => !!twice && twice.size > 0 && twice.has(positionKey(b, stm));

  // Would playing m bring a position up for the third time?
  function repeats(b, m, rules, twice) {
    if (!twice || !twice.size) return false;
    const side = sideOf(b[(m / CELLS) | 0]), u = play(b, m, rules), third = u.win < 0 && isThird(b, 1 - side, twice);
    unplay(b, u);
    return third;
  }

  // The nearest winning square on each line that is clear for the king: a corner, or any edge square.
  function openRoutes(b, k, rules) {
    if (k < 0) return [];
    const out = [];
    for (let d = 0; d < 4; d++) {
      let j = nb(k, d);
      while (j >= 0 && b[j] === EMPTY) {
        if (isGoal(j, rules)) { out.push(j); break; }
        j = nb(j, d);
      }
    }
    return out;
  }

  // Squares where an attacker arriving would capture the king, given the current board.
  function kingKillSquares(b, k, rules) {
    if (k < 0) return [];
    const out = [];
    const need4 = rules.kingCapture === "4_way" || k === THRONE || ADJ_THRONE.includes(k);
    if (need4) {
      let free = -1, missing = 0;
      for (let d = 0; d < 4; d++) {
        const f = nb(k, d);
        const ok = k === THRONE && rules.kingCapture !== "4_way" ? b[f] === ATT : kingHostile(b, f, rules);
        if (!ok) { missing++; free = f; }
      }
      if (missing === 1 && free >= 0 && b[free] === EMPTY) out.push(free);
      return out;
    }
    for (let d = 0; d < 4; d++) {
      const s = nb(k, d);
      if (s >= 0 && b[s] === EMPTY && !isRestricted(s, rules) && kingHostile(b, nb(k, OPP[d]), rules)) out.push(s);
    }
    return out;
  }

  // Can a piece of `side` reach empty square s in one move (optionally ignoring the piece at `skip`)?
  function reachers(b, s, side, rules) {
    const out = [];
    for (let d = 0; d < 4; d++) {
      let j = nb(s, d);
      while (j >= 0) {
        const w = b[j];
        if (w === EMPTY) {
          if (j === THRONE && !rules.thronePassable) break;
          j = nb(j, d); continue;
        }
        if (owns(side, w) && (w === KING || !isRestricted(s, rules))) out.push(j);
        break;
      }
    }
    return out;
  }

  // The wins that are quick to find, or -1: the king reaching his goal, or an attacker landing beside him.
  function quickWin(b, side, rules) {
    const k = kingSquare(b);
    if (k < 0) return -1;
    if (side === 1) {
      const r = openRoutes(b, k, rules);
      return r.length ? k * CELLS + r[0] : -1;
    }
    for (const s of landings(b, k, rules)) {
      for (const f of reachers(b, s, 0, rules)) {
        const m = f * CELLS + s, u = play(b, m, rules), w = u.win;
        unplay(b, u);
        if (w === 0) return m;
      }
    }
    return -1;
  }

  // Where a move can win at once beside the king: the squares that capture him, and with the ring rule any
  // square next to him, because closing a ring there wins too.
  function landings(b, k, rules) {
    if (!rules.encirclement) return kingKillSquares(b, k, rules);
    return [0, 1, 2, 3].map(d => nb(k, d)).filter(s => s >= 0 && b[s] === EMPTY && !isRestricted(s, rules));
  }

  // A winning move for side, or -1. Also finds a move that closes a ring, completes a fort, or (given the
  // positions that have come up twice) wins for the attackers by repetition.
  function winningMove(b, side, rules, twice) {
    const quick = quickWin(b, side, rules);
    if (quick >= 0) return quick;
    const third = side === 0 && twice && twice.size > 0;
    if (side === 0 ? !(rules.encirclement || third) : !rules.edgeFort || rules.escape === "edge") return -1;
    const k = kingSquare(b), fixed = side === 1 && k >= 0 && !onEdge(k); // a fort needs the king on the edge
    for (const m of legalMoves(b, side, rules)) {
      if (fixed && !(((m / CELLS) | 0) === k && onEdge(m % CELLS))) continue;
      const u = play(b, m, rules), won = u.win === side || (third && isThird(b, 1, twice));
      unplay(b, u);
      if (won) return m;
    }
    return -1;
  }

  // How a move ends the game, if it does: "captured", "ring", "escaped", "fort", "repetition" or "".
  function howItEnds(b, m, rules, twice) {
    const side = sideOf(b[(m / CELLS) | 0]), u = play(b, m, rules), how = u.how || (isThird(b, 1 - side, twice) ? "repetition" : "");
    unplay(b, u);
    return how;
  }

  // Fewest king moves to a winning square over empty squares (BFS, capped).
  function kingDistance(b, k, cap, rules) {
    if (k < 0) return 0;
    if (isGoal(k, rules)) return 0;
    const seen = new Uint8Array(CELLS);
    let frontier = [k]; seen[k] = 1;
    for (let dist = 1; dist <= cap; dist++) {
      const next = [];
      for (const i of frontier) {
        for (let d = 0; d < 4; d++) {
          let j = nb(i, d);
          while (j >= 0 && b[j] === EMPTY) {
            if (isGoal(j, rules)) return dist;
            if (!seen[j]) { seen[j] = 1; next.push(j); }
            j = nb(j, d);
          }
        }
      }
      if (!next.length) break;
      frontier = next;
    }
    return cap + 1;
  }

  // Squares the king can slide to from which two ways out are open at once (a fork: one block cannot stop both).
  function forkSquares(b, k, rules) {
    const out = [];
    if (k < 0) return out;
    b[k] = EMPTY;
    for (let d = 0; d < 4; d++) {
      let j = nb(k, d);
      while (j >= 0 && b[j] === EMPTY) {
        if (!isGoal(j, rules)) { b[j] = KING; if (openRoutes(b, j, rules).length >= 2) out.push(j); b[j] = EMPTY; }
        j = nb(j, d);
      }
    }
    b[k] = KING;
    return out;
  }

  // Attackers here seal the corners. They only matter when the corners are the goal.
  const GUARDS = [2, 12, 22, 8, 20, 32, 88, 100, 112, 98, 108, 118];
  function counts(b) {
    let a = 0, d = 0;
    for (let i = 0; i < CELLS; i++) { if (b[i] === ATT) a++; else if (b[i] === DEF) d++; }
    return [a, d];
  }

  /** Static evaluation, attacker-positive, with `stm` to move. The same as points() in engine.c. */
  function evaluate(b, stm, rules) {
    const k = kingSquare(b);
    if (k < 0) return WIN;
    if (isGoal(k, rules)) return -WIN;
    const routes = openRoutes(b, k, rules).length;
    if (stm === 1 && routes) return -WIN + 50;
    if (stm === 0 && quickWin(b, 0, rules) >= 0) return WIN - 50;
    if (stm === 0 && routes >= 2) return -WIN + 100;
    const [a, d] = counts(b);
    let adj = 0;
    for (let q = 0; q < 4; q++) if (kingHostile(b, nb(k, q), rules)) adj++;
    let guards = 0;
    if (rules.escape !== "edge") for (const g of GUARDS) if (b[g] === ATT) guards++;
    const dist = kingDistance(b, k, 4, rules);
    const forks = routes ? 0 : forkSquares(b, k, rules).length;
    if (stm === 1 && forks) return -WIN + 150;
    return 1.5 * (12 - d) - 1.0 * (24 - a) + 1.1 * dist + 0.9 * adj + 0.8 * guards - (stm === 0 ? 2.5 * routes + 4 * Math.min(forks, 2) : 0)
      - (stm === 1 && kingKillSquares(b, k, rules).length ? 0.8 : 0);
  }

  /**
   * The same score as evaluate(), split into named terms (attacker-positive) so the coach can say why
   * one position is better than another. Returns {total, terminal: null | reason, terms: [{key, label, n, w, v}]}.
   */
  function features(b, stm, rules) {
    const k = kingSquare(b), edge = rules.escape === "edge";
    const end = (total, reason) => ({ total, terminal: reason, terms: [] });
    if (k < 0) return end(WIN, "the king is captured");
    if (isGoal(k, rules)) return end(-WIN, "the king has escaped");
    const routes = openRoutes(b, k, rules).length;
    if (stm === 1 && routes) return end(-WIN + 50, "the king has an open line to " + (edge ? "the edge" : "a corner") + " and escapes next move");
    if (stm === 0) {
      const w = quickWin(b, 0, rules);
      if (w >= 0) return end(WIN - 50, "the attackers can " + (howItEnds(b, w, rules) === "ring" ? "close the ring" : "capture the king") + " next move");
    }
    if (stm === 0 && routes >= 2) return end(-WIN + 100, "the king has two open lines to " + (edge ? "the edge" : "corners") + " and only one can be blocked");
    const [a, d] = counts(b);
    let adj = 0;
    for (let q = 0; q < 4; q++) if (kingHostile(b, nb(k, q), rules)) adj++;
    let guards = 0;
    if (!edge) for (const g of GUARDS) if (b[g] === ATT) guards++;
    const dist = kingDistance(b, k, 4, rules);
    const forks = routes ? 0 : forkSquares(b, k, rules).length;
    if (stm === 1 && forks) return end(-WIN + 150, "the king can move to a square that opens two " + (edge ? "ways to the edge" : "corners") + " at once");
    const kill = stm === 1 && kingKillSquares(b, k, rules).length ? 1 : 0;
    const terms = [
      { key: "def", label: "defenders captured", n: 12 - d, w: 1.5 },
      { key: "att", label: "attackers captured", n: 24 - a, w: -1.0 },
      { key: "dist", label: "king's moves to " + (edge ? "the edge" : "the nearest corner"), n: dist, w: 1.1 },
      { key: "adj", label: "hostile squares around the king", n: adj, w: 0.9 },
      ...(edge ? [] : [{ key: "guard", label: "corner guard squares held by attackers", n: guards, w: 0.8 }]),
      { key: "routes", label: "king's open lines to " + (edge ? "the edge" : "corners") + " (attackers to move)", n: stm === 0 ? routes : 0, w: -2.5 },
      { key: "forks", label: "squares where the king can fork two " + (edge ? "ways out" : "corners"), n: stm === 0 ? Math.min(forks, 2) : 0, w: -4 },
      { key: "kill", label: "king one attacker away from capture (defenders to move)", n: kill, w: -0.8 },
    ];
    for (const t of terms) t.v = t.n * t.w;
    return { total: terms.reduce((x, t) => x + t.v, 0), terminal: null, terms };
  }

  // How the coach words the end of a line, for the winner and for the loser.
  const ENDING = {
    captured: ["the king is captured and you win", "the attackers capture the king"],
    escaped: ["the king escapes and you win", "the king escapes"],
    ring: ["the ring is closed and you win", "the attackers close the ring around the king and every defender"],
    fort: ["the king has a fort nobody can break and you win", "the king gets a fort on the edge that nobody can break"],
    repetition: ["the position comes up a third time and you win", "the position comes up a third time, which loses for the defenders"],
  };

  /**
   * The line behind moveValue: me plays m, the opponent picks the reply that is worst for me.
   * Returns {value, reply (-1 if none), ending: null | reason, after: features of the final position}.
   */
  function line(b, m, me, rules, twice) {
    const sign = me === 0 ? 1 : -1, opp = 1 - me;
    const u = play(b, m, rules);
    let out;
    if (u.win === me) out = { value: WIN, reply: -1, ending: ENDING[u.how][0] };
    else if (isThird(b, opp, twice)) out = { value: me === 0 ? WIN : -WIN, reply: -1, ending: ENDING.repetition[me] };
    else if (!hasAnyMove(b, opp, rules)) out = { value: WIN - 1, reply: -1, ending: "they have no legal move left and lose" };
    else {
      const w = winningMove(b, opp, rules, twice);
      if (w >= 0) out = { value: -WIN, reply: w, ending: ENDING[howItEnds(b, w, rules, twice)][1] };
      else {
        let best = Infinity, reply = -1;
        for (const r of legalMoves(b, opp, rules)) {
          const v = replyValue(b, r, me, rules, twice, sign);
          if (v < best) { best = v; reply = r; }
        }
        out = { value: best, reply, ending: null };
      }
    }
    if (out.reply >= 0 && out.ending == null) {
      const ur = play(b, out.reply, rules);
      out.after = features(b, me, rules);
      unplay(b, ur);
    }
    unplay(b, u);
    return out;
  }

  // The position after the opponent's reply r, from my side.
  function replyValue(b, r, me, rules, twice, sign) {
    const ur = play(b, r, rules);
    const v = ur.win === 1 - me ? -WIN : isThird(b, me, twice) ? (me === 0 ? WIN : -WIN)
      : !hasAnyMove(b, me, rules) ? -WIN + 1 : sign * evaluate(b, me, rules);
    unplay(b, ur);
    return v;
  }

  // Every move with its exact two-ply value, best first (slower than choose: no pruning).
  function rankMoves(b, me, rules, twice) {
    return legalMoves(b, me, rules).map(m => ({ m, v: moveValue(b, m, me, rules, -Infinity, twice) })).sort((x, y) => y.v - x.v);
  }

  // Value (from `me`'s side) of playing m, looking at every reply. `floor`: stop early once below it.
  // `twice`: the positions a third visit to which loses for the defenders, from repetition().
  function moveValue(b, m, me, rules, floor, twice) {
    const sign = me === 0 ? 1 : -1, opp = 1 - me;
    const u = play(b, m, rules);
    let val;
    if (u.win === me) val = WIN;
    else if (isThird(b, opp, twice)) val = me === 0 ? WIN : -WIN;
    else if (!hasAnyMove(b, opp, rules)) val = WIN - 1;
    else if (quickWin(b, opp, rules) >= 0) val = -WIN;
    else {
      val = Infinity;
      for (const r of legalMoves(b, opp, rules)) {
        const v = replyValue(b, r, me, rules, twice, sign);
        if (v < val) { val = v; if (val < floor) break; }
      }
    }
    unplay(b, u);
    return val;
  }

  /**
   * Heuristic player. opts: {depth: 1|2, epsilon, rng, twice}. Returns {move, value, scored:[{m,v}]}.
   * `twice` (from repetition()) keeps a defender from repeating into a loss, even with a random move.
   * depth 2 checks every reply before moving (like scripted.HeuristicAgent); depth 1 looks one move ahead.
   */
  function choose(b, me, rules, opts = {}) {
    const rng = opts.rng || Math.random, depth = opts.depth || 2, tie = 0.05, twice = opts.twice;
    const moves = legalMoves(b, me, rules);
    if (!moves.length) return { move: -1, value: -WIN, scored: [] };
    if (opts.epsilon && rng() < opts.epsilon) {
      const safe = me === 1 && twice && twice.size ? moves.filter(m => !repeats(b, m, rules, twice)) : moves;
      const from = safe.length ? safe : moves;
      return { move: from[(rng() * from.length) | 0], value: NaN, scored: [], random: true };
    }
    const w = winningMove(b, me, rules, twice);
    if (w >= 0) return { move: w, value: WIN, scored: [{ m: w, v: WIN }] };
    const sign = me === 0 ? 1 : -1;
    const scored = [];
    let best = -Infinity;
    // order: captures first, so good moves are found early and later ones prune sooner
    const keyed = moves.map(m => { const u = play(b, m, rules); const k = u.caps.length; unplay(b, u); return [k, m]; });
    keyed.sort((x, y) => y[0] - x[0]);
    for (const [, m] of keyed) {
      let v;
      if (depth === 1) {
        const u = play(b, m, rules);
        v = u.win === me ? WIN : isThird(b, 1 - me, twice) ? (me === 0 ? WIN : -WIN) : sign * evaluate(b, 1 - me, rules);
        unplay(b, u);
      } else v = moveValue(b, m, me, rules, best - tie, twice);
      scored.push({ m, v });
      if (v > best) best = v;
    }
    const top = scored.filter(s => s.v >= best - tie);
    const pick = top[(rng() * top.length) | 0];
    scored.sort((x, y) => y.v - x.v);
    return { move: pick.m, value: best, scored };
  }

  // Own pieces of `side` that the opponent could capture with one move right now.
  function hanging(b, side, rules) {
    const out = new Set();
    for (const m of legalMoves(b, 1 - side, rules)) {
      const u = play(b, m, rules);
      for (const [n, w] of u.caps) if (w !== KING) out.add(n);
      unplay(b, u);
    }
    return [...out];
  }

  const api = {
    N, CELLS, THRONE, CORNERS, EMPTY, ATT, DEF, KING, WIN, DEFAULT_RULES, PRESETS,
    isCorner, isRestricted, isGoal, onEdge, startBoard, legalMoves, hasAnyMove, play, unplay, kingSquare, repetition, repeats, isThird, howItEnds,
    openRoutes, forkSquares, kingKillSquares, quickWin, winningMove, kingDistance, evaluate, features, line, rankMoves, moveValue, choose, hanging, counts, sideOf,
  };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.Tafl = api;
})(typeof self !== "undefined" ? self : this);
