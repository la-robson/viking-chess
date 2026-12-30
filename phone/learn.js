/*
 * What the Learn tab teaches, without the drawing: the rules by example, the puzzles of the mini games,
 * and the advice from a player's own saved games. index.html draws it all.
 *
 * Every position, answer and verdict here comes from engine.js, and test_phone_learn.py checks each one
 * against it (and the examples against the C engine). It runs in the page (self.TaflLearn) and in node.
 *
 * Positions are drawn as rows of a window on the 11x11 board: "a" attacker, "d" defender, "k" king.
 * `at` is the window's top left square. Everything outside the window is empty. Moves in examples are
 * [row, column, row, column] inside the window.
 * Texts use {att} {atts} {def} {defs} for the characters the player has chosen: {a att} gives "a beetle",
 * and a capital ({Atts}, {A att}) starts a sentence.
 */
(function (root) {
  "use strict";
  const T = root.Tafl || require("./engine.js");
  const { ATT, DEF, KING, EMPTY, THRONE, WIN, CELLS } = T;
  const SETS = ["historical", "copenhagen"];
  const LETTERS = "abcdefghijk";
  const nm = i => LETTERS[i % 11] + (11 - Math.floor(i / 11));
  const from = m => Math.floor(m / CELLS), to = m => m % CELLS;
  const D4 = [-11, 11, -1, 1];
  const near = (i, d) => { // the neighbour of i in direction d (0 to 3), or -1 off the board
    const j = i + D4[d];
    return j < 0 || j >= CELLS || (d > 1 && Math.floor(j / 11) !== Math.floor(i / 11)) ? -1 : j;
  };
  const join = a => a.length <= 1 ? (a[0] || "") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1];
  const times = n => n === 1 ? "once" : n === 2 ? "twice" : n + " times";

  // names: { att: ["beetle", "beetles"], def: ["robot", "robots"] }
  function say(text, names) {
    return text.replace(/\{(a )?(att|def)(s?)\}/gi, (_, a, side, many) => {
      const word = names[side.toLowerCase()][many ? 1 : 0], capital = a ? a[0] === "A" : side[0] !== side[0].toLowerCase();
      const out = a ? (/^[aeiou]/i.test(word) ? "an " : "a ") + word : word;
      return capital ? out[0].toUpperCase() + out.slice(1) : out;
    });
  }
  const PIECE = { [ATT]: "{att}", [DEF]: "{def}", [KING]: "king" };
  const MANY = ["{atts}", "{defs}"];

  /* ---------- positions ---------- */
  function boardOf(item) {
    if (item.start) return T.startBoard();
    const b = new Int8Array(CELLS), [r0, c0] = item.at;
    item.rows.forEach((row, r) => [...row].forEach((ch, c) => { if (ch !== ".") b[(r0 + r) * 11 + c0 + c] = { a: ATT, d: DEF, k: KING }[ch]; }));
    return b;
  }
  // The window as [row, column, rows, columns]
  const viewOf = item => item.start ? [0, 0, 11, 11] : [item.at[0], item.at[1], item.rows.length, item.rows[0].length];
  const inView = (i, v) => { const r = Math.floor(i / 11), c = i % 11; return r >= v[0] && r < v[0] + v[2] && c >= v[1] && c < v[1] + v[3]; };
  const stepsOf = item => item.steps.map(s => {
    const [r0, c0] = item.start ? [0, 0] : item.at, [a, b, c, d] = s.m;
    return { ...s, m: ((r0 + a) * 11 + c0 + b) * CELLS + (r0 + c) * 11 + c0 + d };
  });
  // The board has eight symmetries. Turn k: a flip for k >= 4, then k % 4 quarter turns. The rules are the same in all of them.
  function turnSquare(i, k) {
    let r = Math.floor(i / 11), c = i % 11;
    if (k >= 4) c = 10 - c;
    for (let q = k % 4; q > 0; q--) [r, c] = [c, 10 - r];
    return r * 11 + c;
  }
  function turned(p, k) {
    const b = boardOf(p), out = new Int8Array(CELLS), v = viewOf(p);
    for (let i = 0; i < CELLS; i++) out[turnSquare(i, k)] = b[i];
    const a = turnSquare(v[0] * 11 + v[1], k), z = turnSquare((v[0] + v[2] - 1) * 11 + v[1] + v[3] - 1, k);
    const rows = [Math.floor(a / 11), Math.floor(z / 11)], cols = [a % 11, z % 11];
    return { board: out, view: [Math.min(...rows), Math.min(...cols), Math.abs(rows[0] - rows[1]) + 1, Math.abs(cols[0] - cols[1]) + 1] };
  }
  // Wide positions are only flipped, so that their squares stay as large as the screen allows.
  const turnsOf = p => { const v = viewOf(p); return v[2] === v[3] ? [0, 1, 2, 3, 4, 5, 6, 7] : [0, 2, 4, 6]; };

  /* ---------- the rules by example ---------- */
  // rules: only for that set. Where the two sets differ, there is one entry for each under the same id.
  const EXAMPLES = [
    { id: "start", group: "The basics", name: "The two sides", start: true, title: "Two sides, not equal",
      text: "24 {atts} wait around the edge. In the middle, 12 {defs} guard one king. The king has to get out, and the {atts} have to stop him.",
      steps: [{ m: [0, 3, 2, 3], say: "The {atts} always move first." }, { m: [3, 5, 3, 8], say: "Then the two sides take turns, one piece at a time." }] },
    { id: "move", group: "The basics", name: "Moving", title: "Every piece slides", at: [2, 2], show: [4, 1],
      rows: [".......", "...d...", "...d...", "..dk...", ".d...a.", ".......", "......."],
      text: "A piece moves in a straight line, up, down or sideways, as far as it likes, like a rook in chess. It can't jump over a piece. The sprouts show where this {def} can go.",
      steps: [{ m: [4, 1, 4, 4], say: "The {att} is in the way, so the {def} can get no further." }] },
    { id: "throne", group: "The basics", name: "The throne", rules: "historical", title: "The throne is for the king", at: [2, 2], show: [3, 0],
      rows: [".......", ".......", "...k...", "a......", ".......", "...d...", "......."],
      text: "The square in the middle is the throne. Only the king may stop on it, and in these rules only he may cross it. This {att} has to stop beside it.",
      steps: [{ m: [3, 0, 3, 2], say: "This is as far as the {att} can go." }, { m: [2, 3, 3, 3], say: "The king may go back to his throne." }] },
    { id: "throne", group: "The basics", name: "The throne", rules: "copenhagen", title: "Only the king stops on the throne", at: [2, 2], show: [3, 0],
      rows: [".......", ".......", "...k...", "a......", ".......", "...d...", "......."],
      text: "The square in the middle is the throne. Only the king may stop on it. When it is empty, other pieces may slide across to the far side.",
      steps: [{ m: [3, 0, 3, 5], say: "The {att} slides straight across." }, { m: [2, 3, 3, 3], say: "The king may go back to his throne." }] },

    { id: "capture", group: "Capturing", name: "Capturing", title: "Catch a piece between two of yours", at: [2, 2],
      rows: [".......", ".......", "...d..a", "..dkd..", "...d...", ".da...d", "a......"],
      text: "Close in on an enemy from both sides, in a straight line, and it is taken off the board. Left and right works, and so does above and below. Slanting lines don't count.",
      steps: [{ m: [5, 6, 5, 3], say: "The {att} is caught between two {defs}." }] },
    { id: "double", group: "Capturing", name: "Two at once", title: "One move can take several", at: [0, 2],
      rows: [".....a.", ".......", "...d...", "da....d", "..a.d..", ".dk...a", "..d...."],
      text: "The piece you move can close more than one trap. The king helps to capture like any other piece, so he can be one side of a trap too.",
      steps: [{ m: [3, 6, 3, 2], say: "Two {atts} go. One was caught against a {def}, the other against the king." }] },
    { id: "between", group: "Capturing", name: "Stepping between", title: "Walking in between is safe", at: [2, 2],
      rows: [".......", ".a.a...", "...d...", "...kd..", "...d...", "..d....", "......."],
      text: "A trap only counts when the other side moves to close it. If you step between two enemies yourself, nothing happens.",
      steps: [{ m: [5, 2, 1, 2], say: "The {def} stands between two {atts} and is safe. For these two to take it, one would have to move away and come back." }] },
    { id: "empty", group: "Capturing", name: "The empty throne", title: "The empty throne helps to capture", at: [2, 2],
      rows: [".....k.", ".......", ".......", "..d....", "...a...", "......d", ".a....."],
      text: "When the king is away, the empty throne counts as an enemy for any piece next to it. Both sides can use it.",
      steps: [{ m: [6, 1, 3, 1], say: "The {def} is caught between {a att} and the empty throne." }, { m: [5, 6, 5, 3], say: "The {defs} can do the same to {a att}." }] },
    { id: "corner", group: "Capturing", name: "Corners and edge", rules: "historical", title: "Corners and edges don't capture", at: [0, 0],
      rows: [".da....", ".......", ".......", ".......", "a....d.", "....dkd", ".....d."],
      text: "In these rules a corner is an ordinary square. This {def} is safe beside the empty corner, and the edge of the board never captures anything.",
      steps: [{ m: [4, 0, 0, 0], say: "Any piece may stop in a corner. Now there are {atts} on both sides, and that does take the {def}." }] },
    { id: "corner", group: "Capturing", name: "Corners and edge", rules: "copenhagen", title: "An empty corner helps to capture", at: [0, 0],
      rows: [".d.....", ".......", ".......", "..a....", ".....d.", "....dkd", ".....d."],
      text: "Only the king may stop in a corner. An empty corner counts as an enemy for any piece next to it, just like the empty throne. The edge of the board never helps.",
      steps: [{ m: [3, 2, 0, 2], say: "The {def} is caught between {a att} and the empty corner." }] },
    { id: "wall", group: "Capturing", name: "Shieldwall", rules: "copenhagen", title: "The shieldwall takes a whole row", at: [0, 2],
      rows: [".add...", "..aa...", ".......", ".......", "....a..", "..dkd..", "...d..."],
      text: "Two or more pieces side by side on the edge can be taken together. Each needs an enemy in front of it, and the last enemy has to land on the edge to close the row. An empty corner can close the other end.",
      steps: [{ m: [4, 4, 0, 4], say: "Both {defs} go at once. A king standing in such a row would not be taken." }] },

    { id: "win", group: "The king", name: "How the king wins", rules: "historical", title: "The king runs for the edge", at: [0, 2],
      rows: [".......", ".a...a.", ".......", ".a.k.a.", "...d...", "..d....", "......."],
      text: "The king wins the moment he reaches any square on the edge of the board, marked in sunny yellow.",
      steps: [{ m: [3, 3, 0, 3], say: "He is out, and his side has won.", ends: "escaped" }] },
    { id: "win", group: "The king", name: "How the king wins", rules: "copenhagen", title: "The king runs for a corner", at: [0, 0],
      rows: ["....k.a", "...a...", ".a.....", ".......", ".....d.", "....d..", ".....d."],
      text: "The king has to reach one of the four sunny corners. The edge on its own is not enough: here he is on the edge and has not won yet.",
      steps: [{ m: [0, 4, 0, 0], say: "He is in the corner, and his side has won.", ends: "escaped" }] },
    { id: "open", group: "The king", name: "Catching the king", rules: "historical", title: "Two are enough in the open", at: [2, 2],
      rows: [".......", "..ak...", "...d...", ".......", ".......", "....a..", "......."],
      text: "Away from his throne the king is caught like any other piece, by two {atts} on opposite sides. Then the {atts} win.",
      steps: [{ m: [5, 4, 1, 4], say: "The king is caught, and the {atts} have won.", ends: "captured" }] },
    { id: "open", group: "The king", name: "Catching the king", rules: "copenhagen", title: "It takes four to catch the king", at: [2, 2],
      rows: [".......", ".a.....", "ak....a", ".a.....", "....d..", "...d...", "......."],
      text: "The king is caught only when {atts} stand on all four sides of him. On the edge of the board one side is always missing, so he can't be caught there.",
      steps: [{ m: [2, 6, 2, 2], say: "All four sides are closed, and the {atts} have won.", ends: "captured" }] },
    { id: "beside", group: "The king", name: "Beside the throne", title: "Beside the throne it takes three", at: [2, 2],
      rows: [".......", ".d.....", "....a..", "....k..", "....a..", "..d....", ".....a."],
      text: "Next to the throne, three {atts} catch the king. The empty throne closes the fourth side.",
      steps: [{ m: [6, 5, 3, 5], say: "Three {atts} and the empty throne: the king is caught.", ends: "captured" }] },
    { id: "onthrone", group: "The king", name: "On the throne", title: "On the throne it takes four", at: [2, 2],
      rows: [".......", ".d.....", "...a...", "..ak..a", "...a...", ".......", "....d.."],
      text: "While the king sits on his throne, the {atts} need all four sides.",
      steps: [{ m: [3, 6, 3, 4], say: "The fourth {att} arrives, and the king is caught.", ends: "captured" }] },
    { id: "guard", group: "The king", name: "The last guard", rules: "historical", title: "The last guard can fall", at: [2, 2],
      rows: [".....a.", ".d.....", "...a...", "..akd..", "...a...", ".......", "......."],
      text: "The king is on his throne with {atts} on three sides and {a def} on the fourth. That {def} can now be caught against its own king.",
      steps: [{ m: [0, 5, 3, 5], say: "The last guard falls. One more {att} beside the king would catch him." }] },

    { id: "ring", group: "Other endings", name: "Closing the ring", title: "A closed ring wins", at: [2, 2],
      rows: ["......a", "..a.a..", ".a.d.a.", "a..kd.a", ".a...a.", "..a.a..", "...a..."],
      text: "The {atts} also win by cutting the king and every {def} off from the edge. {Atts} that touch only at their corners leave no gap.",
      steps: [{ m: [0, 6, 0, 3], say: "The ring is closed. Nobody inside can reach the edge any more, so the {atts} have won.", ends: "ring" }] },
    { id: "fort", group: "Other endings", name: "Edge fort", rules: "copenhagen", title: "A fort on the edge wins", at: [0, 2],
      rows: [".adk.da", "..ad...", "...a...", ".......", "....d..", "..d....", "......a"],
      text: "The king can also win on the edge without reaching a corner. His {defs} must wall him in so that no {att} can ever take them, and he must still have room to move.",
      steps: [{ m: [4, 4, 1, 4], say: "Nothing can break this wall, and the king can still step sideways. His side has won.", ends: "fort" }] },
    { id: "repeat", group: "Other endings", name: "Repeating", start: true, title: "Don't go back and forth", quick: true,
      text: "When the same position comes up for the third time, the king's side loses. So it is up to the {defs} to try something else.",
      steps: [{ m: [0, 3, 1, 3], say: "Both sides step out…" }, { m: [3, 5, 3, 6] }, { m: [1, 3, 0, 3], say: "…and back again." }, { m: [3, 6, 3, 5], say: "This is the starting position for the second time." },
        { m: [0, 3, 1, 3], say: "They do it all again…" }, { m: [3, 5, 3, 6] }, { m: [1, 3, 0, 3] }, { m: [3, 6, 3, 5], say: "The third time. The {defs} have lost.", ends: "repetition" }] },
    { id: "stuck", group: "Other endings", name: "No moves left", title: "No move left loses", at: [0, 2],
      rows: ["..dad..", "......d", ".......", ".......", "...d...", "..dkd..", "......."],
      text: "If a side has no move it can make on its turn, it loses. It is rare, but here there is only one {att} left.",
      steps: [{ m: [1, 6, 1, 3], say: "The last {att} is boxed in and can't move, so the {defs} have won.", ends: "stuck" }] },
  ];
  const examples = set => EXAMPLES.filter(e => !e.rules || e.rules === set);

  /* ---------- mini games ---------- */
  // side: who the player is. goal: how judge() decides; any move that reaches it counts.
  const PUZZLES = {
    capture: [
      { id: "first", side: 1, at: [2, 2], rows: [".......", "...d...", "...d...", "..dkd.d", ".....a.", ".....d.", "...d..."], ask: "Take the {att}." },
      { id: "attack", rules: "historical", side: 0, at: [2, 2], rows: ["..a....", "ad.....", "...d...", "..dkd..", "...d...", ".......", ".....a."], ask: "Take {a def}." },
      { id: "king", side: 1, at: [2, 2], rows: [".......", "...a...", ".......", "..dk..a", "...d.a.", ".....d.", "......."], ask: "The king can capture too. Take {a att} with him." },
      { id: "throne", side: 1, at: [2, 2], rows: [".......", ".......", "...d...", "..a....", "a..kd..", "...d...", ".d....."], ask: "The throne is empty. Use it to take {a att}." },
      { id: "throne2", side: 0, at: [2, 2], rows: [".......", ".......", "....d..", ".a..kd.", "...dd..", "a......", "......."], ask: "The empty throne works for you as well. Take {a def}." },
      { id: "corner", rules: "copenhagen", side: 1, at: [0, 0], rows: [".a.....", ".......", ".......", "..d....", ".....d.", "....dkd", ".....d."], ask: "Use the empty corner to take the {att}." },
      { id: "guard", rules: "historical", side: 0, at: [2, 2], rows: [".......", ".......", "...a...", "..akd..", "...a...", ".....a.", "......."], ask: "Take the king's last guard." },
      { id: "two", side: 1, n: 2, at: [2, 2], rows: [".......", ".......", "...d...", "..dkd..", "...d...", ".da.ad.", "......."], ask: "Take two {atts} with one move." },
      { id: "wall", rules: "copenhagen", side: 0, n: 2, at: [0, 0], rows: [".......", "a......", "da.....", "da.....", "....ad.", "....dkd", ".....d."], ask: "Take both {defs} on the edge with a shieldwall." },
      { id: "three", side: 1, n: 3, at: [0, 2], rows: ["...d...", "...a...", ".da.ad.", ".......", "...d...", "..dkd..", "...d..."], ask: "Can you take three at once?" },
    ],
    king: [
      { id: "row", rules: "historical", at: [2, 2], rows: [".......", "..ak..a", "...d...", "..d.d..", "...d...", ".......", "......."], ask: "The king has left his throne. Catch him between two {atts}." },
      { id: "column", rules: "historical", at: [2, 2], rows: [".......", ".......", "...d...", ".a.....", ".kd....", "a...d.a", "......."], ask: "Catch the king. Look at which {att} has a clear way." },
      { id: "cross", rules: "historical", at: [2, 2], rows: [".......", "...a...", "..d....", "....d..", ".......", "a...ka.", "...d..."], ask: "Catch the king. Remember who may cross the throne." },
      { id: "four", rules: "copenhagen", at: [2, 2], rows: ["..a....", ".ak...a", "..a....", ".......", "..d.d..", "...d...", "......."], ask: "Three sides are closed. Close the fourth." },
      { id: "below", rules: "copenhagen", at: [2, 2], rows: [".......", ".d...d.", ".......", "..d....", "....a..", "...aka.", "a......"], ask: "Find the {att} that can finish it." },
      { id: "across", rules: "copenhagen", at: [2, 2], rows: [".......", ".......", ".a.....", "ak....a", ".a.....", "...d...", "....d.."], ask: "The throne is empty, and here {atts} may slide across it." },
      { id: "beside", at: [2, 2], rows: [".....a.", ".d.....", "....a..", "....k..", "....a..", "..d....", "......."], ask: "The king is beside his throne. The empty throne holds one side of him." },
      { id: "home", at: [2, 2], rows: [".......", ".d.....", "...a...", "..ak...", "...a...", ".d.....", "....a.."], ask: "The king is on his throne. One side is still open." },
      { id: "ring", at: [2, 2], rows: [".......", "..aaa..", ".a...a.", ".a.k.a.", ".a.d.a.", "..aa..a", "......."], ask: "No need to touch him this time. Close the ring." },
    ].map(p => ({ ...p, side: 0 })),
    escape: [
      { id: "left", rules: "historical", at: [0, 0], rows: [".......", "...a...", ".......", "...k.a.", ".......", "...d...", "......."], ask: "One way out is clear. Take the king to the edge." },
      { id: "home", rules: "historical", at: [0, 0], rows: ["...aa.a", ".......", ".a.....", ".......", ".......", "....dkd", ".....d."], ask: "Straight from his throne to the edge." },
      { id: "narrow", rules: "historical", at: [0, 0], rows: ["...a...", "a......", "a.k...a", ".......", ".d.....", ".......", "..a...."], ask: "Three ways are blocked. Find the fourth." },
      { id: "cross", rules: "historical", at: [0, 2], rows: ["..a....", "....a..", ".a.....", ".......", ".......", ".......", "..dk.a.", "...d..."], ask: "The king may cross his empty throne." },
      { id: "either", rules: "historical", at: [0, 0], rows: [".......", ".a.....", "....k.a", "a......", ".......", "....d..", "..a...."], ask: "There is more than one way out. Any of them wins." },
      { id: "corner", rules: "copenhagen", at: [0, 0], rows: ["....k.a", "....a..", ".......", "..a....", ".......", ".......", "....d.."], ask: "Take the king into a corner." },
      { id: "side", rules: "copenhagen", at: [0, 0], rows: [".......", "..a....", ".......", "k.a....", ".......", "a......", "...d..."], ask: "Which corner can he reach?" },
      { id: "long", rules: "copenhagen", at: [0, 0], rows: [".a.k.......", "...d.......", "......a....", ".........a.", "..a........", "....d.d....", ".....a....."], ask: "One corner is guarded. Try the long way round." },
      { id: "fort", rules: "copenhagen", at: [0, 2], rows: [".adk.da", "..ad...", "...a...", ".......", ".....d.", "..d.d..", "a......"], ask: "No corner is open. Finish the fort around the king instead." },
      { id: "fort2", rules: "copenhagen", at: [0, 2], rows: ["..dk..a", "..add..", "...a...", ".....d.", ".......", ".d.....", "....a.."], ask: "Another fort. Which side is still open?" },
    ].map(p => ({ ...p, side: 1 })),
    fork: [
      { id: "up", rules: "historical", at: [0, 0], rows: ["...a...a...", ".....a.....", "..a.....a..", "...........", "a.........a", ".a..dkd..a.", ".....a....."], ask: "Move the king to where two ways to the edge are open at once." },
      { id: "step", rules: "historical", at: [0, 0], rows: ["a....a...d.", ".aa........", "...........", "...a.k..a..", "...a.......", "...d..a...a", ".....d....."], ask: "The king needs a row that is clear on both sides." },
      { id: "down", rules: "historical", at: [0, 0], rows: [".a.........", "...d.......", "......a....", "d..k.a..a..", "...........", "..a........", "..aa.a....."], ask: "Open two ways to the edge at once." },
      { id: "past", rules: "historical", at: [0, 0], rows: ["a..........", "....d.d....", "...........", "..a.k.a.a..", "....a......", "..........a", ".....a.a..."], ask: "{Atts} on three sides, and there is still a way." },
      { id: "choice", rules: "historical", at: [0, 0], rows: ["a......a.d.", "...d.a.....", ".......a...", "...........", "...........", "..dka...d..", "a..a..a...."], ask: "Here more than one square works." },
      { id: "up", rules: "copenhagen", at: [0, 0], rows: ["...........", ".d......a..", "..........a", "d....k.....", ".....a....d", ".d..a.a....", "..a.a......"], ask: "Move the king to where he can reach two corners." },
      { id: "nook", rules: "copenhagen", at: [0, 0], rows: ["...........", ".k........d", "...........", "...a.....a.", ".....a....d", ".a..a......", "...aaa....."], ask: "He is close to one corner. Make it two." },
      { id: "between", rules: "copenhagen", at: [0, 0], rows: ["...........", "a....a..a..", "...k.......", "d..a.......", "...a.....a.", ".........a.", ".d........d"], ask: "Open two corners at once." },
      { id: "right", rules: "copenhagen", at: [0, 0], rows: ["...........", "...........", "dda.a......", "a.a.....k.d", "...........", "........a..", ".....aa...."], ask: "Which edge is clear all the way along?" },
      { id: "long", rules: "copenhagen", at: [0, 0], rows: ["...........", "d.....a..a.", ".d........a", "...........", "....k......", "..a.....d.a", "...aa..a.d."], ask: "It is a long run, and it works." },
    ].map(p => ({ ...p, side: 1 })),
    block: [
      { id: "near", rules: "historical", at: [0, 0], rows: [".......", ".a.a...", ".......", "...k.a.", ".......", "..a....", "...d..."], ask: "The king has a clear way to the edge. Block it." },
      { id: "reach", rules: "historical", at: [0, 0], rows: [".......", ".....da", ".a.....", ".......", ".a..kd.", "....d..", "......."], ask: "Only one {att} can get there in time." },
      { id: "both", rules: "historical", at: [0, 0], rows: ["..a....", ".......", ".......", "...ka..", "...d...", ".......", ".a....."], ask: "He has two ways out, and you can't block both. Is there something better?" },
      { id: "fork", rules: "historical", deep: true, at: [0, 0], rows: [".......a.d.", "...........", "......a....", "..a....kd..", "......a.d..", "...a.......", "....da.a..."], ask: "The king can't escape yet, but his next move would open two ways out. Stop that now." },
      { id: "fork2", rules: "historical", deep: true, at: [0, 0], rows: ["...a...a...", ".....a.....", "..a.....a..", "...........", "a.........a", ".a..dkd..a.", ".....a....."], ask: "Find the row he wants, and get there first." },
      { id: "near", rules: "copenhagen", at: [0, 0], rows: ["....k.a", "....a..", ".......", "..a....", ".......", ".......", "....d.."], ask: "The king has a clear way to the corner. Block it." },
      { id: "reach", rules: "copenhagen", at: [0, 0], rows: [".......", "...d.a.", "......a", ".......", "k......", "a......", "...d..."], ask: "Only one {att} can get there in time." },
      { id: "far", rules: "copenhagen", at: [0, 0], rows: [".a.k.......", "...d.......", ".........a.", "......d....", "..a........", "....d.d....", ".....a....."], ask: "Look along the whole edge." },
      { id: "fork", rules: "copenhagen", deep: true, at: [0, 0], rows: ["...........", ".d......a..", "..........a", "d....k.....", ".....a....d", ".d..a.a....", "..a.a......"], ask: "The king can't escape yet, but his next move would open two corners. Stop that now." },
      { id: "fork2", rules: "copenhagen", deep: true, at: [0, 0], rows: ["...........", "a....a..a..", "...k.......", "d..a.......", "...a.....a.", ".........a.", ".d........d"], ask: "He is looking at two corners again. Spoil it." },
    ].map(p => ({ ...p, side: 0 })),
    guard: [
      { id: "step", rules: "historical", at: [2, 2], rows: ["..a....", ".......", "d.k.d..", "..a....", "....a..", "d......", "....a.."], ask: "The {atts} are about to close in from above and below. Get the king out of the trap." },
      { id: "block", rules: "historical", at: [2, 2], rows: [".......", ".......", ".......", ".....a.", "....dkd", "d......", ".....a."], ask: "The king can't move. Fill the square the {atts} need." },
      { id: "take", rules: "historical", at: [2, 2], rows: [".......", ".......", ".a.....", ".......", "dka....", ".a.d...", ".....d."], ask: "Take away {a att} that holds him." },
      { id: "self", rules: "historical", at: [2, 2], rows: [".......", ".a....d", ".......", "..a....", "ak.d...", ".a.d...", "......."], ask: "The king can look after himself here. Remember what the empty throne does." },
      { id: "either", rules: "historical", at: [2, 2], rows: ["...a.a.", "....a..", "....dkd", ".....a.", "....d..", ".....d.", "....d.."], ask: "One {att} above him, one below. Break the trap." },
      { id: "step", rules: "copenhagen", at: [2, 2], rows: [".......", "..ad...", "daka...", ".......", "..a....", ".......", ".....d."], ask: "Three sides are closed and the fourth is about to be. Move the king." },
      { id: "block", rules: "copenhagen", at: [2, 2], rows: ["...d...", ".......", "..ad...", ".a...d.", ".aka...", "..a....", "......."], ask: "The king can't get out of this one alone. Who can reach the open square?" },
      { id: "take", rules: "copenhagen", at: [2, 2], rows: ["d......", "...aa..", "..a.ka.", "....a..", ".......", ".......", "..d...."], ask: "Take away {a att} that holds him." },
      { id: "self", rules: "copenhagen", at: [2, 2], rows: [".......", "......a", ".......", "......d", "...a...", "da.ka..", "...a..."], ask: "The king can look after himself here." },
      { id: "either", rules: "copenhagen", at: [2, 2], rows: [".......", "..d.a..", "...aka.", ".....a.", ".d..a..", ".......", "......."], ask: "One {def} can break this trap in two ways." },
    ].map(p => ({ ...p, side: 1 })),
    save: [
      { id: "first", side: 1, at: [2, 2], rows: ["..a....", "ad.....", "...d...", "..dkd..", "...d...", ".....da", "......."] },
      { id: "backed", side: 1, at: [2, 2], rows: [".......", ".ad...a", "...d...", "..dkd..", "...d...", ".add...", "......a"] },
      { id: "attack", side: 0, at: [2, 2], rows: [".......", "....a..", "...d...", "..dkd..", ".a.d...", ".d.....", ".....a."] },
      { id: "throne", side: 1, at: [2, 2], rows: ["......a", "...d...", "..dkd..", ".......", "...d...", "a......", ".....a."] },
      { id: "king", rules: "historical", side: 1, at: [2, 2], rows: [".......", ".a.....", "..a....", ".....d.", ".......", "a.ka...", "..d...."] },
      { id: "guard", rules: "historical", side: 1, at: [2, 2], rows: [".....d.", ".......", "...a...", "..akd..", "...a...", ".......", ".....a."] },
      { id: "corner", rules: "copenhagen", side: 1, at: [0, 0], rows: [".d.....", ".......", "......a", "..a....", ".....d.", "....dkd", ".....d."] },
      { id: "king", rules: "copenhagen", side: 1, at: [2, 2], rows: ["..a....", ".ak...a", "..a....", ".......", "....d..", ".......", "......."] },
    ].map(p => ({ ...p, ask: "One of your pieces can be taken next move. Which one?" })),
  };
  const GOAL = { capture: "capture", king: "catch", escape: "escape", fork: "fork", block: "block", guard: "guard", save: "save" };
  const GAMES = [
    { id: "capture", name: "Catch a piece", about: "Close the trap and take a piece, or two, or three.", icon: "attacker", mood: "dizzy" },
    { id: "king", name: "Catch the king", about: "Play the attackers and end the game in one move.", icon: "attacker" },
    { id: "escape", name: "Escape", about: "Find the king's way out in one move.", icon: "king", mood: "happy" },
    { id: "fork", name: "Two ways out", about: "Put the king where two ways out are open, so one block can't stop him.", icon: "king" },
    { id: "block", name: "Block the escape", about: "Stop the king before he runs.", icon: "attacker", mood: "happy" },
    { id: "guard", name: "Keep the king safe", about: "The king is about to be caught. Find the move that saves him.", icon: "king", mood: "dizzy" },
    { id: "save", name: "Save your piece", about: "Spot which of your pieces is in danger, then save it.", icon: "defender", mood: "dizzy" },
    { id: "quick", name: "Sixty seconds", about: "Against the clock: how many pieces can you take?", icon: "defender", mood: "happy", timed: true },
  ];
  const puzzles = (game, set) => (PUZZLES[game] || []).filter(p => !p.rules || p.rules === set).map(p => ({ ...p, goal: GOAL[game] }));

  /* ---------- judging a move ---------- */
  // The player's pieces that the other side could take next move, the king included.
  function inDanger(b, side, R) {
    const out = new Set();
    for (const m of T.legalMoves(b, 1 - side, R)) {
      const u = T.play(b, m, R);
      for (const [n] of u.caps) out.add(n);
      T.unplay(b, u);
    }
    return out;
  }
  // A move by which `side` takes the piece on square n, or -1.
  function takes(b, n, side, R) {
    for (const m of T.legalMoves(b, side, R)) {
      const u = T.play(b, m, R), hit = u.caps.some(c => c[0] === n);
      T.unplay(b, u);
      if (hit) return m;
    }
    return -1;
  }
  const onGoal = R => R.escape === "edge" ? "the edge" : "a corner";
  // How each piece was caught, for the move u just played on b.
  function howCaught(b, u, side) {
    if (u.wall) return "The whole row falls to the shieldwall.";
    const at = to(u.m), ways = u.caps.filter(c => c[1] !== KING).map(([n, v]) => {
      const d = [0, 1, 2, 3].find(q => near(at, q) === n), f = d == null ? -1 : near(n, d), w = f < 0 ? EMPTY : b[f];
      const other = w === KING ? (side ? "the king" : "its own king") : w === EMPTY ? (f === THRONE ? "the empty throne" : "the empty corner") : null;
      return { n, v, other };
    });
    if (ways.length === 1) return `The ${PIECE[ways[0].v]} was caught ${ways[0].other ? "against " + ways[0].other : "between two of your pieces"}.`;
    return `${["", "", "Two", "Three"][ways.length] || ways.length} at once! Each ${PIECE[ways[0].v]} was trapped on its own line.`;
  }
  // Why a move that landed on `at` caught nothing.
  function whyNot(b, at, side, R) {
    const notes = [];
    for (let d = 0; d < 4; d++) {
      const n = near(at, d);
      if (n < 0 || b[n] === EMPTY || b[n] === KING || T.sideOf(b[n]) === side) continue;
      const f = near(n, d), who = PIECE[b[n]];
      if (f < 0) notes.push(`The ${who} is against the edge, and the edge doesn't help to capture.`);
      else if (b[f] === EMPTY) notes.push(T.isCorner(f) ? "An empty corner doesn't help to capture in these rules." : `You are beside the ${who}, but nothing of yours is on its far side, ${nm(f)}.`);
      else if (b[f] === KING && side === 0) notes.push(`The king is on the far side of that ${who}, and he won't help you.`);
      else notes.push(`Another ${PIECE[b[f]]} covers its far side.`);
    }
    return notes[0] || "That piece didn't land beside an enemy. A trap needs one of your pieces on each side, in a straight line.";
  }
  // Squares a runner would cross from the king to the edge, past everything but attackers: the gap in a ring.
  function gapPath(b) {
    const k = T.kingSquare(b), back = new Map([[k, -1]]), queue = [k];
    for (const s of queue) {
      if (T.onEdge(s)) { const path = []; for (let i = s; i !== k; i = back.get(i)) path.push(i); return path.reverse(); }
      for (let d = 0; d < 4; d++) { const t = near(s, d); if (t >= 0 && b[t] !== ATT && !back.has(t)) { back.set(t, s); queue.push(t); } }
    }
    return [];
  }
  function kingStillFree(b, p, R) {
    if (p.id === "ring") return { text: "There is still a gap in the ring.", path: gapPath(b) };
    const k = T.kingSquare(b), beside = [0, 1, 2, 3].map(d => near(k, d)), held = beside.filter(s => s >= 0 && b[s] === ATT).length;
    const open = beside.filter(s => s >= 0 && b[s] !== ATT && !(s === THRONE && b[s] === EMPTY));
    if (R.kingCapture === "4_way" || k === THRONE || beside.includes(THRONE))
      return { text: `He is still free on ${open.length === 1 ? "one side" : open.length + " sides"}: ${join(open.map(nm))}.`, path: open };
    return { text: held ? "He is held on one side only. You need {a att} on the opposite side as well." : "Nobody is beside him. You need {atts} on two opposite sides." };
  }

  /**
   * Did move m reach the goal of puzzle p on board b? Returns { ok, text, then, path }: `then` is a move by the
   * other side that shows what went wrong, and `path` holds squares to point at. b is left as it was.
   */
  function judge(p, b, m, R) {
    const side = p.side, opp = 1 - side, u = T.play(b, m, R), taken = u.caps.filter(c => c[1] !== KING).length;
    const no = (text, then = -1, path = []) => ({ ok: false, text, then, path });
    const yes = (text, path = []) => ({ ok: true, text, then: -1, path });
    const run = () => T.winningMove(b, 1, R);
    try {
      if (p.goal === "capture") {
        if (taken >= (p.n || 1)) return yes(howCaught(b, u, side));
        if (taken) return no(`That takes ${taken === 1 ? "one" : "two"}. One move here can take ${p.n === 2 ? "two" : "three"}.`);
        return no(whyNot(b, to(m), side, R));
      }
      if (p.goal === "catch") {
        if (u.win === 0) return yes(u.how === "ring" ? "The ring is closed. Nobody inside can reach the edge, so the {atts} win." : "The king is caught, and the {atts} win.");
        const free = kingStillFree(b, p, R), w = run();
        return no(free.text + (w >= 0 ? " And now he gets away." : ""), w, free.path || []);
      }
      if (p.goal === "escape") {
        if (u.win === 1) return yes(u.how === "fort" ? "The fort is finished. Nobody can break it, so the {defs} win." : `The king reaches ${onGoal(R)}, and the {defs} win.`);
        const caught = T.winningMove(b, 0, R);
        const why = /^fort/.test(p.id) ? "The wall around the king still has a gap." : u.v === KING ? `He is not at ${onGoal(R)} yet.` : `Only the king can win this, by reaching ${onGoal(R)}.`;
        return no(why + (caught >= 0 ? " And now the {atts} catch him." : ""), caught);
      }
      if (p.goal === "fork") {
        const ways = T.openRoutes(b, T.kingSquare(b), R);
        if (u.win === 1) return yes("The king is out already.");
        let stop = T.winningMove(b, 0, R);
        if (stop >= 0) return no("The {atts} catch the king there.", stop);
        if (!ways.length) return no(`From there the king has no clear way to ${onGoal(R)}.`);
        for (const r of T.legalMoves(b, 0, R)) {
          const w = T.play(b, r, R), out = run() >= 0;
          T.unplay(b, w);
          if (!out) { stop = r; break; }
        }
        if (stop >= 0) return no("That opens one way out, and one move blocks it.", stop, ways);
        return yes(`Two ways are open. Whichever one the {atts} block, the king takes the other.`, ways);
      }
      if (p.goal === "block") {
        if (u.win === 0) return yes("Even better than a block: the king is caught.");
        const w = run();
        if (w >= 0) return no(`The king still has a clear way to ${onGoal(R)}.`, w);
        const k = T.kingSquare(b), forks = p.deep ? T.forkSquares(b, k, R) : [];
        if (forks.length) {
          const then = k * CELLS + forks[0], v = T.play(b, then, R), path = T.openRoutes(b, forks[0], R);
          T.unplay(b, v);
          return no("The king steps across, and now two ways out are open. You can only block one.", then, path);
        }
        const loose = inDanger(b, 0, R).has(to(m));
        return yes((p.deep ? "Stopped. He can no longer open two ways at once." : "Blocked. The king has to think again.") + (loose ? " Watch that {att}, though: it can be taken there." : ""));
      }
      if (p.goal === "guard") {
        if (u.win === 1) return yes("The king is out, which is the best answer of all.");
        const w = T.winningMove(b, 0, R), moved = u.v === KING;
        if (w >= 0) return no(moved ? "He can be caught there too." : taken ? "That takes a piece, but the king can still be caught." : "The king can still be caught.", w, [T.kingSquare(b)]);
        return yes(taken ? "The trap is broken, and the king is safe." : moved ? "He is out of the trap." : "That fills the square they needed. The king is safe.");
      }
      // save: nothing of the player's can be taken any more
      if (u.win === side) return yes("That wins the game on the spot, which is the best answer of all.");
      const left = inDanger(b, side, R);
      if (left.size) {
        const n = left.has(T.kingSquare(b)) ? T.kingSquare(b) : [...left][0];
        return no(b[n] === KING ? "The king can still be caught." : `The ${PIECE[b[n]]} on ${nm(n)} can be taken.`, takes(b, n, opp, R), [n]);
      }
      const other = T.winningMove(b, opp, R);
      if (other >= 0) return no(side ? "Your pieces are safe, but the {atts} win." : "Your pieces are safe, but the king gets away.", other);
      return yes(taken ? "You took the attacker. Nothing of yours is in danger now.".replace("attacker", PIECE[u.caps[0][1]]) : from(m) === p.spot ? "It moved out of reach. Nothing of yours is in danger now." : "It is covered now. Nothing of yours is in danger.");
    } finally { T.unplay(b, u); }
  }
  const solutions = (p, b, R) => T.legalMoves(b, p.side, R).filter(m => judge(p, b, m, R).ok);
  // The solution worth showing: one that wins or takes the most, and leaves nothing to be taken.
  function bestSolution(p, b, R, view) {
    let best = -1, top = -Infinity;
    for (const m of solutions(p, b, R)) {
      if (view && !inView(to(m), view)) continue;
      const u = T.play(b, m, R), v = u.win === p.side ? 100 : u.caps.length * 3 - inDanger(b, p.side, R).size - (T.winningMove(b, 1 - p.side, R) >= 0 ? 50 : 0);
      T.unplay(b, u);
      if (v > top) { top = v; best = m; }
    }
    return best;
  }
  // The first question of "Save your piece": is the piece on square n the one in danger?
  function spot(b, side, n, R) {
    const danger = inDanger(b, side, R);
    if (danger.has(n)) return { ok: true, text: `The ${PIECE[b[n]]} on ${nm(n)} could be taken next move. Now make a move that saves it.` };
    if (T.sideOf(b[n]) !== side) return { ok: false, text: "Tap one of your own pieces." };
    const beside = [0, 1, 2, 3].filter(d => { const s = near(n, d); return s >= 0 && b[s] !== EMPTY && T.sideOf(b[s]) !== side; });
    if (b[n] === KING) return { ok: false, text: "The king is safe for now. Look again." };
    return { ok: false, text: beside.length ? `That one is next to ${side ? "{a att}" : "{a def}"}, but nobody can get to its far side next move. Look again.` : "That one is safe: no enemy is close enough to trap it. Look again." };
  }

  /* ---------- the timed round: made-up positions with a piece to take ---------- */
  function quickPosition(side, R, rng = Math.random) {
    const pick = n => Math.floor(rng() * n);
    for (;;) {
      const view = [pick(5), pick(5), 7, 7], b = new Int8Array(CELLS), squares = []; // every such window holds the throne
      for (let i = 0; i < CELLS; i++) if (inView(i, view) && !T.isRestricted(i, R)) squares.push(i);
      const put = (n, v) => { while (n > 0) { const i = squares[pick(squares.length)]; if (!b[i]) { b[i] = v; n--; } } };
      b[THRONE] = KING;
      for (const s of [49, 71, 59, 61]) if (rng() < 0.75) b[s] = DEF;
      put(side ? 5 + pick(3) : 6 + pick(3), ATT);
      put(side ? 4 + pick(3) : 3 + pick(3), DEF);
      if (T.winningMove(b, 0, R) >= 0 || T.winningMove(b, 1, R) >= 0) continue;
      const good = T.legalMoves(b, side, R).filter(m => { const u = T.play(b, m, R), hit = u.caps.length > 0; T.unplay(b, u); return hit; });
      if (good.length && good.length <= 4 && good.every(m => inView(to(m), view))) return { board: b, view, side, goal: "capture", id: "quick" };
    }
  }

  /* ---------- advice from the player's own games ---------- */
  const SLIPS = ["inacc", "mistake", "blunder"];
  // What a slip cost. A thrown-away win counts as 10, not 2000, and a slower way to a certain win as 2.
  const cost = mv => mv.value > WIN - 300 ? 2 : Math.min(10, Number.isFinite(mv.loss) ? mv.loss : 0);
  const forced = v => v <= -WIN + 300;

  /**
   * Replays one saved game and notes, for each of the player's rated moves, what kind of slip it was, if any.
   * Stops at the first move that does not fit the rules, so that a damaged record can do no harm.
   */
  function readGame(g) {
    const out = [];
    if (!g || !Array.isArray(g.moves) || !g.rules) return out;
    const R = g.rules, me = g.humanPlayer, opp = 1 - me, b = T.startBoard(), { twice } = T.repetition([], R);
    let own = 0;
    for (let i = 0; i < g.moves.length; i++) {
      const mv = g.moves[i], side = i % 2;
      if (!T.legalMoves(b, side, R).includes(mv.a)) break;
      if (mv.by === "human" && side === me) {
        own++;
        if (mv.rating) out.push(note(g, i, own, b, mv, me, opp, R, twice));
      }
      T.play(b, mv.a, R);
    }
    return out;
  }
  function note(g, ply, own, b, mv, me, opp, R, twice) {
    const slip = SLIPS.includes(mv.rating), next = g.moves[ply + 1]?.a, n = { game: g, ply, own, me, slip, cost: slip ? cost(mv) : 0, hint: !!mv.hint, rating: mv.rating, kind: null };
    const best = Number.isInteger(mv.best) && mv.best !== mv.a && T.legalMoves(b, me, R).includes(mv.best) ? mv.best : -1;
    const k = T.kingSquare(b), look = m => { const u = T.play(b, m, R), r = { win: u.win, caps: u.caps.length, threat: u.win < 0 ? T.winningMove(b, opp, R, twice) : -1, hang: u.win < 0 ? T.hanging(b, me, R) : [], forks: me === 0 && u.win < 0 ? T.forkSquares(b, T.kingSquare(b), R).length : 0 }; T.unplay(b, u); return r; };
    const winNow = T.winningMove(b, me, R, twice) >= 0, routes = T.openRoutes(b, k, R).length, mine = look(mv.a);
    const saved = best >= 0 ? look(best) : null;
    Object.assign(n, { best, next, board: slip ? b.slice() : null, chances: { win: winNow, won: mine.win === me, took: mine.caps > 0, take: !winNow && (best >= 0 ? saved.caps > 0 : mine.caps > 0) } });
    // As the attackers: the king had one clear line, and it could be blocked
    n.chances.block = me === 0 && !winNow && routes > 0 && (mine.threat < 0 || (saved && saved.threat < 0));
    n.chances.blocked = n.chances.block && mine.threat < 0;
    if (!slip) return n;
    const avoidable = saved && saved.threat < 0 && !forced(mv.bestValue ?? 0);
    const how = mine.threat < 0 ? "" : (() => { const u = T.play(b, mv.a, R), h = T.howItEnds(b, mine.threat, R, twice); T.unplay(b, u); return h; })();
    if (how && avoidable) n.kind = how === "escaped" ? "line" : how === "captured" ? "king" : null; // (the rare endings are not a pattern)
    else if (winNow) n.kind = "win";
    else if (saved && me === 1 && T.forkSquares(b, k, R).includes(to(best)) && from(best) === k) n.kind = "fork";
    else if (saved && me === 0 && mine.forks > 0 && !saved.forks) n.kind = "forked";
    else if (saved && saved.caps > 0 && !mine.caps) n.kind = "capture";
    else if (saved && mine.hang.length > saved.hang.length) { n.kind = "left"; n.lost = mine.hang; }
    else if (saved && me === 1 && k === THRONE && from(best) === k && own >= 6) n.kind = "home";
    if (n.kind === "left" && next != null) { const u = T.play(b, mv.a, R); if (T.legalMoves(b, opp, R).includes(next)) { const v = T.play(b, next, R); n.taken = v.caps.some(c => mine.hang.includes(c[0])); T.unplay(b, v); } T.unplay(b, u); }
    return n;
  }

  // What each pattern is called, what to say about it, and which mini game practises it.
  const PATTERNS = {
    left: { title: "Pieces left where they can be taken", game: "save",
      text: (n, where, s) => `${n} ${where} you left a piece where it could be taken${s.taken ? `, and ${s.taken === s.count ? "every time" : times(s.taken)} it was` : ""}.`,
      tip: "Before you let go of a piece, look at each of your pieces that stands next to an enemy. Can another enemy reach the far side?" },
    capture: { title: "Captures you didn't take", game: "capture", text: (n, where) => `${n} ${where} the coach would have taken a piece and you played something else.`,
      tip: "Look for enemy pieces that already have one of yours beside them. They need only one more." },
    win: { title: "Wins you didn't see", game: s => s.sides[1] >= s.sides[0] ? "escape" : "king", text: (n, where) => `${n} ${where} you could have won with one move and played something else.`,
      tip: "Start every turn by asking whether you can end the game now." },
    line: { title: "The king's way out left open", game: "block", text: (n, where) => `${n} ${where}, playing the attackers, you left the king a clear way out that you could have closed.`,
      tip: "Before each move, follow the king's four lines. If one is clear to the end, close it first." },
    forked: { title: "Letting the king open two ways", game: "block", text: (n, where) => `${n} ${where}, playing the attackers, you let the king reach a square with two ways out.`,
      tip: "Look one step ahead: where could the king stand next, and what would be open from there?" },
    king: { title: "The king left in danger", game: "guard", text: (n, where) => `${n} ${where}, playing the defenders, you left the king where he could be caught at once.`,
      tip: "After choosing a move, check the squares on both sides of the king before you play it." },
    fork: { title: "Chances for two ways out", game: "fork", text: (n, where) => `${n} ${where} the king could have opened two ways out at once, and you played something else.`,
      tip: "One clear way out gets blocked. Look for the square that gives him two." },
    home: { title: "The king stays home too long", game: "fork", text: (n, where) => `${n} ${where} the coach would have moved the king off his throne and you kept him there.`,
      tip: "Once a line is open beside him, let the king set off. The attackers only get closer." },
    side: { title: null, game: s => s.side ? "fork" : "block" },
    phase: { title: null, game: s => ({ early: "capture", middle: "save", late: "save" })[s.phase] },
  };
  const PHASES = { early: [1, 8], middle: [9, 20], late: [21, Infinity] };
  const PHASE_WORDS = { early: "in your first eight moves", middle: "between your 9th and 20th moves", late: "after your 20th move" };
  const LEAST = 3; // a pattern needs at least this many moves
  const ENOUGH = { games: 1, moves: 12 };

  /**
   * notes: the results of readGame() for the player's games, newest first.
   * Returns { enough, games, moves, advice: [{ key, title, text, tip, count, cost, game, moment }], single, praise }.
   * single: with no pattern to report, the one move that cost the most, told as a one-off (null if there was none).
   */
  function advise(notes) {
    const lists = notes.filter(l => l.length), all = lists.flat();
    const out = { enough: lists.length >= ENOUGH.games && all.length >= ENOUGH.moves, games: lists.length, moves: all.length, advice: [], single: null, praise: null };
    const gamesOf = l => new Set(l.map(n => n.game.id)).size, sum = l => l.reduce((x, n) => x + n.cost, 0);
    const good = l => l.filter(n => !n.slip).length;
    if (!out.enough) return out;
    const worst = l => l.slice().sort((x, y) => (y.best >= 0) - (x.best >= 0) || y.cost - x.cost || y.game.startedAt - x.game.startedAt || x.ply - y.ply)[0];
    const add = (key, list, total, extra = {}) => {
      const pattern = PATTERNS[key], count = list.length, g = gamesOf(list), s = { count, taken: list.filter(n => n.taken).length, sides: [0, 1].map(q => list.filter(n => n.me === q).length), ...extra };
      const n = count + " times", where = g === 1 ? "in one game" : `in ${g} games`;
      out.advice.push({ key, count, games: g, cost: total, title: extra.title || pattern.title, text: extra.text || pattern.text(n, where, s), tip: extra.tip || pattern.tip,
        game: typeof pattern.game === "function" ? pattern.game(s) : pattern.game, moment: worst(list) });
    };
    for (const key of Object.keys(PATTERNS)) {
      const list = all.filter(n => n.kind === key);
      if (list.length >= LEAST) add(key, list, sum(list));
    }
    // One side clearly weaker than the other: only with a fair number of moves as both
    const as = [0, 1].map(q => all.filter(n => n.me === q));
    if (Math.min(as[0].length, as[1].length) >= 20 && Math.min(gamesOf(as[0]), gamesOf(as[1])) >= 2) {
      const rate = as.map(l => good(l) / l.length), weak = rate[0] < rate[1] ? 0 : 1, slips = as[weak].filter(n => n.slip);
      if (Math.abs(rate[0] - rate[1]) >= 0.15 && slips.length >= LEAST) {
        const names = ["the attackers", "the defenders"], pc = q => Math.round(100 * rate[q]);
        add("side", slips, sum(as[weak]) - sum(as[1 - weak]) * as[weak].length / as[1 - weak].length, { side: weak, title: `${weak ? "Defending" : "Attacking"} is your weaker side`,
          text: `As ${names[weak]}, ${pc(weak)}% of your moves were good ones, against ${pc(1 - weak)}% as ${names[1 - weak]}. ${slips.length} of them cost you something.`,
          tip: weak ? "As the defenders, think about the king's way out first and captures second." : "As the attackers, think about closing the king in first and captures second." });
      }
    }
    // Slips bunched in one part of the game
    const slips = all.filter(n => n.slip);
    if (slips.length >= 6) for (const [phase, [lo, hi]] of Object.entries(PHASES)) {
      const inside = l => l.filter(n => n.own >= lo && n.own <= hi), there = inside(slips), moves = inside(all).length, rest = all.length - moves;
      if (there.length < 5 || rest < 10 || gamesOf(there) < 2 || there.length / slips.length < 0.6 || there.length / slips.length < moves / all.length + 0.2) continue;
      add("phase", there, sum(there) - (sum(slips) - sum(there)) * moves / rest, { phase, title: { early: "A shaky start", middle: "The middle of the game", late: "The end of the game" }[phase],
        text: `${there.length} of your ${slips.length} weaker moves came ${PHASE_WORDS[phase]}.`,
        tip: { early: "Early on, open a path for the king or get ready to block one, and don't put pieces next to enemies without a reason.", middle: "When the pieces meet, check what each move leaves open to capture.", late: "With fewer pieces left, one slip decides the game. Take a moment longer over each move." }[phase] });
    }
    out.advice = out.advice.filter(a => a.cost > 0).sort((x, y) => y.cost - x.cost || y.count - x.count).slice(0, 3);
    if (!out.advice.length && slips.length) {
      const n = worst(slips), pattern = PATTERNS[n.kind], s = { sides: [0, 1].map(q => +(n.me === q)) };
      out.single = { key: n.kind, title: "Your costliest move so far", text: "One slip is not a habit, but this move cost you more than any other.", tip: pattern ? pattern.tip : "",
        game: !pattern ? null : typeof pattern.game === "function" ? pattern.game(s) : pattern.game, moment: n };
    }

    // One thing that goes well. Moves made after a hint don't count.
    const free = all.filter(n => !n.hint), share = (key, chance, done, least, text) => {
      const l = free.filter(chance), d = l.filter(done).length;
      return l.length >= least && d / l.length >= 0.7 ? { key, share: d / l.length, count: d, text: text(d, l.length) } : null;
    };
    const of = (d, n) => d === n ? `all ${n} times` : `${d} times out of ${n}`;
    out.praise = [
      share("win", n => n.chances.win, n => n.chances.won, 3, (d, n) => `You finish what you start. When you could win with one move, you did it ${of(d, n)}.`),
      share("block", n => n.chances.block, n => n.chances.blocked, 3, (d, n) => `You keep an eye on the king. When he had a clear way out that could be closed, you closed it ${of(d, n)}.`),
      share("capture", n => n.chances.take, n => n.chances.took, 4, (d, n) => `You have an eye for captures. When taking a piece was a good move, you did it ${of(d, n)}.`),
    ].filter(Boolean).sort((x, y) => y.share - x.share)[0] || null;
    if (!out.praise) {
      const best = free.filter(n => n.rating === "best").length;
      if (best >= 5) out.praise = { key: "best", count: best, text: `${best} of your ${free.length} moves were as good as the coach's own choice.` };
    }
    return out;
  }

  const api = { SETS, EXAMPLES, GAMES, PATTERNS, examples, puzzles, boardOf, viewOf, inView, stepsOf, turned, turnSquare, turnsOf, say, judge, solutions, bestSolution, spot, inDanger, quickPosition, readGame, advise, nm };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.TaflLearn = api;
})(typeof self !== "undefined" ? self : this);
