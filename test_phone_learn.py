"""
Checks what the Learn tab of the phone page teaches (phone/learn.js): every rule example and
every mini-game position against the C engine, which is the specification, and the advice
against made-up games with a known habit. Needs node; the tests are skipped without it.

Run with:  python -m unittest test_phone_learn
"""
import json
import os
import re
import subprocess
import unittest

import numpy as np

from fast_engine import Engine
from game import HnefataflEnv
from test_phone_rules import NODE, RULES

PHONE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phone")
SETS = ("historical", "copenhagen")
ATTACKER, DEFENDER, KING = 1, 2, 3
CORNERS = {0, 10, 110, 120}
THRONE = 60


def run_js(code, data=None):
    """Runs `code` (a function of the engine T, the lessons L and the data) in node and returns its result."""
    script = ("const T = require(process.argv[1] + '/engine.js'), L = require(process.argv[1] + '/learn.js');"
              "const data = JSON.parse(require('fs').readFileSync(0));"
              f"console.log(JSON.stringify(({code})(T, L, data)));")
    out = subprocess.run([NODE, "-e", script, PHONE], input=json.dumps(data), capture_output=True, text=True)
    if out.returncode:
        raise AssertionError(out.stderr)
    return json.loads(out.stdout)


def square(name):
    return (11 - int(name[1:])) * 11 + "abcdefghijk".index(name[0])


def edge(i):
    return i < 11 or i >= 110 or i % 11 in (0, 10)


class Rules:
    """The C engine on flat lists, for one rule set."""

    def __init__(self, name):
        self.name, self.engine = name, Engine(RULES[name])

    def legal(self, board, side):
        return self.engine.legal(np.array(board, dtype=np.int8).reshape(11, 11), side).tolist()

    def play(self, board, side, move):
        """The board after the move, and who has won: 0 attackers, 1 defenders or None."""
        after = np.array(board, dtype=np.int8).reshape(11, 11)
        result = self.engine.play(after, side, move)
        return after.reshape(-1).tolist(), result - 1 if result else None

    def goal(self, i):
        return edge(i) if self.name == "historical" else i in CORNERS

    def wins(self, board, side):
        return [m for m in self.legal(board, side) if self.play(board, side, m)[1] == side]

    def taken(self, before, after, side):
        """Pieces of the other side that the move of `side` took."""
        theirs = (ATTACKER,) if side else (DEFENDER, KING)
        return sum(v in theirs for v in before) - sum(v in theirs for v in after)

    def in_danger(self, board, side):
        """Squares of `side` that the other side can clear with one move."""
        mine = (DEFENDER, KING) if side else (ATTACKER,)
        out = set()
        for m in self.legal(board, 1 - side):
            after = self.play(board, 1 - side, m)[0]
            out |= {i for i, v in enumerate(board) if v in mine and after[i] not in mine}
        return out


# What each example claims: per move, the squares captured, and how the last move ends the game.
CLAIMS = {
    "start": [[], []], "move": [[]], "throne": [[], []], "capture": [["e4"]], "double": [["d8", "e7"]], "between": [[]],
    "empty": [["e6"], ["f5"]], "corner": [["b11"]], "wall": [["e11", "f11"]], "win": [[]], "beside": [["g6"]],
    "onthrone": [["f6"]], "guard": [["g6"]], "ring": [[]], "fort": [[]], "repeat": [[]] * 8, "stuck": [[]],
}
ENDS = {"win": "escaped", "open": "captured", "beside": "captured", "onthrone": "captured", "ring": "ring", "fort": "fort",
        "repeat": "repetition", "stuck": "stuck"}
ONLY = {"historical": {"guard"}, "copenhagen": {"wall", "fort"}}


@unittest.skipIf(NODE is None, "node is not installed")
class LearnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = {name: Rules(name) for name in SETS}
        cls.examples = run_js("""(T, L) => Object.fromEntries(L.SETS.map(set => [set, L.examples(set).map(e => ({id: e.id, start: !!e.start,
            board: [...L.boardOf(e)], view: L.viewOf(e), steps: L.stepsOf(e), show: e.show}))]))""")
        cls.puzzles = run_js("""(T, L) => Object.fromEntries(L.SETS.map(set => [set, L.GAMES.flatMap(g => L.puzzles(g.id, set).map(p => {
            const b = L.boardOf(p), R = T.PRESETS[set], view = L.viewOf(p);
            return {game: g.id, id: p.id, goal: p.goal, side: p.side, n: p.n || 1, deep: !!p.deep, board: [...b], view,
              best: L.bestSolution(p, b, R, view), danger: [...L.inDanger(b, p.side, R)],
              judged: T.legalMoves(b, p.side, R).map(m => ({m, ...L.judge(p, b, m, R)})), same: L.boardOf(p).join() === b.join()};
        }))]))""")

    def check_position(self, name, board, where):
        """Pieces stand where they may, and nobody has won yet."""
        rules = self.rules[name]
        self.assertEqual(board.count(KING), 1, where)
        self.assertLessEqual(board.count(ATTACKER), 24, where)
        self.assertLessEqual(board.count(DEFENDER), 12, where)
        for i in {THRONE} | (CORNERS if name == "copenhagen" else set()):
            self.assertIn(board[i], (0, KING), where)
        k = board.index(KING)
        self.assertFalse(rules.goal(k), where)
        for side in (0, 1):
            self.assertTrue(rules.legal(board, side), where)
        # A ring is only noticed when the attackers move, so look for a way out from the king and every defender.
        reached, queue = set(), [i for i in range(121) if edge(i) and board[i] != ATTACKER]
        while queue:
            i = queue.pop()
            if i in reached:
                continue
            reached.add(i)
            queue += [j for j in (i - 11, i + 11, i - 1 if i % 11 else -1, i + 1 if i % 11 < 10 else -1) if 0 <= j < 121 and board[j] != ATTACKER]
        self.assertTrue(any(board[i] in (DEFENDER, KING) for i in reached), where)

    def test_examples_do_what_they_say(self):
        for name, examples in self.examples.items():
            rules = self.rules[name]
            other = SETS[1 - SETS.index(name)]
            self.assertEqual({e["id"] for e in examples}, (set(CLAIMS) | {"open"}) - ONLY[other])
            for e in examples:
                where, board, side, claims = (name, e["id"]), e["board"], None, CLAIMS.get(e["id"], [["f8" if name == "historical" else "d7"]])
                self.check_position(name, board, where)
                self.assertEqual(len(e["steps"]), len(claims), where)
                for i, (step, squares) in enumerate(zip(e["steps"], claims)):
                    mover = 0 if board[step["m"] // 121] == ATTACKER else 1
                    self.assertIn(side, (None, 1 - mover), where)  # the sides take turns
                    side = mover
                    self.assertIn(step["m"], rules.legal(board, side), where)
                    after, winner = rules.play(board, side, step["m"])
                    gone = [j for j in range(121) if board[j] and not after[j] and j != step["m"] // 121]
                    self.assertEqual(sorted(gone), sorted(map(square, squares)), where)
                    last = i == len(claims) - 1
                    ends = ENDS.get(e["id"]) if last else None
                    self.assertEqual(step.get("ends"), ends, where)
                    if ends == "stuck":
                        self.assertEqual((winner, rules.legal(after, 1 - side)), (None, []), where)
                    elif ends and ends != "repetition":
                        self.assertEqual(winner, 1 if ends in ("escaped", "fort") else 0, where)
                    else:
                        self.assertIsNone(winner, where)
                        self.assertTrue(rules.legal(after, 1 - side), where)
                    board = after
                    self.assertTrue(e["start"] or all(e["view"][0] <= j // 11 < e["view"][0] + 7 and e["view"][1] <= j % 11 < e["view"][1] + 7
                                                      for j in range(121) if board[j]), where)

    def example(self, name, key):
        return next(e for e in self.examples[name] if e["id"] == key)

    def at(self, name, key, row, column):
        view = self.example(name, key)["view"]
        return (view[0] + row) * 11 + view[1] + column

    def test_the_repetition_example_in_game_py(self):
        for name in SETS:
            env = HnefataflEnv(rule_config=RULES[name])
            env.reset()
            steps = self.example(name, "repeat")["steps"]
            for i, step in enumerate(steps):
                _, _, over, _, info = env.step(step["m"])
                self.assertEqual(over, i == len(steps) - 1)
            self.assertEqual(info["is_attacker_win"], 1.0)

    def test_what_the_example_texts_add(self):
        """Claims in the words that the shown moves do not prove."""
        for name, rules in self.rules.items():
            # Moving: the shown piece is stopped by the piece in its way
            board = self.example(name, "move")["board"]
            reach = {m % 121 for m in rules.legal(board, 1) if m // 121 == self.at(name, "move", 4, 1)}
            self.assertIn(self.at(name, "move", 4, 4), reach)
            self.assertFalse(reach & {self.at(name, "move", 4, c) for c in (5, 6)})
            # The throne: only the king stops there, and only the Copenhagen rules let others across
            board = self.example(name, "throne")["board"]
            row = {m % 121 - self.at(name, "throne", 3, 0) for m in rules.legal(board, 0) if m // 121 == self.at(name, "throne", 3, 0) and m % 121 // 11 == 5}
            self.assertEqual({c for c in row if c > 0}, {1, 2} if name == "historical" else {1, 2, 4, 5, 6, 7, 8})
            # Slanting lines don't count: a piece between two enemies at its corners stays
            board = [0] * 121
            board[THRONE], board[square("c3")], board[square("b2")], board[square("k4")] = KING, ATTACKER, DEFENDER, DEFENDER
            self.assertEqual(rules.play(board, 1, square("k4") * 121 + square("d4"))[0][square("c3")], ATTACKER)
            # The edge never helps to capture, and neither side can use it
            board = [0] * 121
            board[THRONE], board[square("a5")], board[square("b9")], board[square("j3")] = KING, ATTACKER, DEFENDER, DEFENDER
            self.assertEqual(rules.play(board, 1, square("b9") * 121 + square("b5"))[0][square("a5")], ATTACKER)
            # Beside the throne two are not enough, and on it three are not
            for key, gap in (("beside", (2, 4)), ("onthrone", (2, 3))):
                e = self.example(name, key)
                board = list(e["board"])
                board[self.at(name, key, *gap)] = 0
                self.assertIsNone(rules.play(board, 0, e["steps"][0]["m"])[1])
        # An empty corner: an enemy to both sides in Copenhagen, nothing in the historical rules
        for name, falls in (("historical", False), ("copenhagen", True)):
            for victim, mover in ((ATTACKER, DEFENDER), (DEFENDER, ATTACKER)):
                board = [0] * 121
                board[THRONE], board[square("b11")], board[square("c5")] = KING, victim, mover
                after = self.rules[name].play(board, 0 if mover == ATTACKER else 1, square("c5") * 121 + square("c11"))[0]
                self.assertEqual(after[square("b11")] == 0, falls)
        # Copenhagen: two attackers do not catch the king in the open, and nobody catches him on the edge
        rules, e = self.rules["copenhagen"], self.example("copenhagen", "open")
        board = list(e["board"])
        board[self.at("copenhagen", "open", 1, 1)] = 0
        self.assertIsNone(rules.play(board, 0, e["steps"][0]["m"])[1])
        board = [0] * 121
        board[square("e11")], board[square("d11")], board[square("f11")], board[square("e2")], board[square("h5")] = KING, ATTACKER, ATTACKER, ATTACKER, DEFENDER
        self.assertIsNone(rules.play(board, 0, square("e2") * 121 + square("e10"))[1])
        # A king in the row of a shieldwall is not taken, and an empty corner can close the far end
        e = self.example("copenhagen", "wall")
        board = list(e["board"])
        board[THRONE], board[self.at("copenhagen", "wall", 0, 2)] = 0, KING
        after, winner = rules.play(board, 0, e["steps"][0]["m"])
        self.assertEqual((winner, after[self.at("copenhagen", "wall", 0, 2)], after[self.at("copenhagen", "wall", 0, 3)]), (None, KING, 0))
        board = [0] * 121
        for key, v in {"b11": DEFENDER, "c11": DEFENDER, "b10": ATTACKER, "c10": ATTACKER, "d6": ATTACKER, "f6": KING}.items():
            board[square(key)] = v
        after = rules.play(board, 0, square("d6") * 121 + square("d11"))[0]
        self.assertEqual((after[square("b11")], after[square("c11")]), (0, 0))
        # Historical: after the last guard has fallen, one more attacker beside the king catches him
        rules, e = self.rules["historical"], self.example("historical", "guard")
        after = rules.play(e["board"], 0, e["steps"][0]["m"])[0]
        self.assertTrue(rules.wins(after, 0))

    def reaches(self, rules, p, m):
        """Does the move reach the goal of the puzzle? Decided with the C engine alone."""
        board, side = p["board"], p["side"]
        after, winner = rules.play(board, side, m)
        if p["goal"] == "capture":
            return rules.taken(board, after, side) >= p["n"]
        if p["goal"] in ("catch", "escape"):
            return winner == side
        if winner is not None:
            return winner == side
        if p["goal"] == "save":
            return not rules.in_danger(after, side) and not rules.wins(after, 1 - side)
        if p["goal"] == "guard":
            return not rules.wins(after, 0)
        ways = rules.wins(after, 1)
        if p["goal"] == "block":
            if ways or not p["deep"]:
                return not ways
            # deep: no king move may open two ways at once either
            k = after.index(KING)
            for q in rules.legal(after, 1):
                if q // 121 == k:
                    then, won = rules.play(after, 1, q)
                    if won is None and len(self.lines(rules, then)) >= 2:
                        return False
            return True
        if not ways or rules.wins(after, 0):  # fork: every answer leaves the king a way out
            return False
        for r in rules.legal(after, 0):
            then, won = rules.play(after, 0, r)
            if won is not None or not rules.wins(then, 1):
                return False
        return True

    def lines(self, rules, board):
        """The directions in which the king can run straight to his goal."""
        k, out = board.index(KING), set()
        for m in rules.legal(board, 1):
            t = m % 121
            if m // 121 == k and rules.goal(t):
                out.add((np.sign(t // 11 - k // 11), np.sign(t % 11 - k % 11)))
        return out

    def test_every_position_and_every_answer(self):
        for name, puzzles in self.puzzles.items():
            rules, count = self.rules[name], {}
            for p in puzzles:
                where, board, side, view = (name, p["game"], p["id"]), p["board"], p["side"], p["view"]
                count[p["game"]] = count.get(p["game"], 0) + 1
                self.assertTrue(p["same"], where)  # judging leaves the board alone
                self.check_position(name, board, where)
                inside = lambda i: view[0] <= i // 11 < view[0] + view[2] and view[1] <= i % 11 < view[1] + view[3]  # noqa: E731
                self.assertTrue(all(inside(i) for i in range(121) if board[i]), where)
                moves = [j["m"] for j in p["judged"]]
                self.assertEqual(sorted(moves), sorted(rules.legal(board, side)), where)
                right = {j["m"] for j in p["judged"] if j["ok"]}
                self.assertEqual(right, {m for m in moves if self.reaches(rules, p, m)}, where)
                # Something to find, and something to get wrong
                self.assertTrue(any(inside(m % 121) for m in right), where)
                self.assertLess(len(right), 0.45 * len(moves), where)
                self.assertIn(p["best"], right, where)
                self.assertTrue(inside(p["best"] % 121), where)
                after, winner = rules.play(board, side, p["best"])
                self.assertTrue(winner == side or not rules.wins(after, 1 - side), where)  # the shown answer is no blunder
                # Nobody is about to win already, unless that is what the puzzle is about
                now = rules.wins(board, side), rules.wins(board, 1 - side)
                if p["goal"] in ("capture", "fork", "save") or p["deep"]:
                    self.assertEqual((now[0], now[1] if p["id"] != "king" or p["goal"] != "save" else []), ([], []), where)
                if p["goal"] == "block" and not p["deep"]:
                    self.assertTrue(now[1], where)
                if p["goal"] == "guard":
                    self.assertFalse(now[0], where)
                    self.assertTrue(now[1], where)
                if p["goal"] == "save":
                    self.assertEqual(len(p["danger"]), 1, where)
                    self.assertEqual(set(p["danger"]), rules.in_danger(board, side), where)
                for j in p["judged"]:
                    self.assertTrue(j["text"], where)
                    if j["ok"]:
                        self.assertEqual(j["then"], -1, where)
                    elif j["then"] >= 0:  # the answer that shows what was wrong does something to the player
                        after = rules.play(board, side, j["m"])[0]
                        self.assertIn(j["then"], rules.legal(after, 1 - side), where)
                        then, won = rules.play(after, 1 - side, j["then"])
                        if p["goal"] == "save":
                            self.assertTrue(won == 1 - side or rules.taken(after, then, 1 - side), where)
                        elif p["goal"] == "fork":
                            self.assertTrue(won == 0 or not rules.wins(then, 1), where)
                        elif p["deep"] and won is None:
                            self.assertGreaterEqual(len(self.lines(rules, then)), 2, where)
                        else:
                            self.assertEqual(won, 1 - side, where)
                    if not j["ok"] and p["goal"] in ("block", "guard", "save"):
                        self.assertGreaterEqual(j["then"], 0, where)
            self.assertEqual(set(count), {"capture", "king", "escape", "fork", "block", "guard", "save"})
            self.assertGreaterEqual(min(count.values()), 5, count)

    def test_turned_positions_keep_their_answers(self):
        bad = run_js("""(T, L) => L.SETS.flatMap(set => L.GAMES.flatMap(g => L.puzzles(g.id, set).flatMap(p => {
            const R = T.PRESETS[set], b = L.boardOf(p), right = L.solutions(p, b, R);
            return L.turnsOf(p).filter(k => {
              const t = L.turned(p, k), want = right.map(m => L.turnSquare(Math.floor(m / 121), k) * 121 + L.turnSquare(m % 121, k)).sort((x, y) => x - y);
              const inside = [...t.board.keys()].every(i => !t.board[i] || L.inView(i, t.view));
              return !inside || t.view[3] < t.view[2] - 1 || L.solutions(p, t.board, R).sort((x, y) => x - y).join() !== want.join();
            }).map(k => [set, g.id, p.id, k]);
        })))""")
        self.assertEqual(bad, [])

    def test_the_first_question_of_save_your_piece(self):
        wrong = run_js("""(T, L) => L.SETS.flatMap(set => L.puzzles("save", set).flatMap(p => {
            const b = L.boardOf(p), R = T.PRESETS[set], danger = L.inDanger(b, p.side, R);
            return [...b.keys()].filter(i => L.spot(b, p.side, i, R).ok !== danger.has(i) || !L.spot(b, p.side, i, R).text).map(i => [set, p.id, i]);
        }))""")
        self.assertEqual(wrong, [])

    def test_the_timed_round_always_has_something_to_take(self):
        made = run_js("""(T, L) => {
            let seed = 5; const rng = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
            return L.SETS.flatMap(set => [0, 1].flatMap(side => Array.from({length: 60}, () => { const q = L.quickPosition(side, T.PRESETS[set], rng); return {set, side, view: q.view, board: [...q.board]}; })));
        }""")
        for q in made:
            rules, v = self.rules[q["set"]], q["view"]
            self.check_position(q["set"], q["board"], q)
            self.assertTrue(all(v[0] <= i // 11 < v[0] + 7 and v[1] <= i % 11 < v[1] + 7 for i in range(121) if q["board"][i]))
            good = [m for m in rules.legal(q["board"], q["side"]) if rules.taken(q["board"], rules.play(q["board"], q["side"], m)[0], q["side"])]
            self.assertTrue(1 <= len(good) <= 4 and all(v[0] <= m % 121 // 11 < v[0] + 7 and v[1] <= m % 121 % 11 < v[1] + 7 for m in good), q)
            self.assertEqual((rules.wins(q["board"], 0), rules.wins(q["board"], 1)), ([], []))

    def test_texts_fit_any_characters(self):
        texts = run_js("""(T, L) => {
            const raw = [...L.EXAMPLES.flatMap(e => [e.title, e.text, ...e.steps.map(s => s.say || "")]), ...L.SETS.flatMap(set => L.GAMES.flatMap(g => L.puzzles(g.id, set).flatMap(p => {
              const b = L.boardOf(p), R = T.PRESETS[set];
              return [p.ask, ...T.legalMoves(b, p.side, R).map(m => L.judge(p, b, m, R).text), ...[...b.keys()].filter(i => b[i]).map(i => L.spot(b, p.side, i, R).text)];
            })))];
            return [...new Set(raw)].map(t => L.say(t, {att: ["ant", "ants"], def: ["duck", "ducks"]}));
        }""")
        self.assertGreater(len(texts), 100)
        for text in texts:
            self.assertNotRegex(text, r"[{}]|undefined|NaN|\ba ant|\ban duck", text)
            self.assertNotRegex(text, r"^[a-z]", text)


# Plays games between the coach and a player with a habit, and rates the player's moves as the page does.
PLAYED = """(T, L, {set, side, habit, games, plies, every, drop}) => {
  const R = {...T.PRESETS[set]}, W = T.WIN, out = [];
  let seed = 7; const rng = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
  const after = (b, m, f) => { const u = T.play(b, m, R), r = f(u); T.unplay(b, u); return r; };
  const habits = {
    left: (b, m, best) => { // more pieces in reach than after the coach's move, which takes nothing itself
      const reach = q => after(b, q, u => u.win < 0 && T.winningMove(b, 1 - side, R) < 0 && !u.caps.length ? T.hanging(b, side, R).length : -1), good = reach(best);
      return good >= 0 && reach(m) > good && T.winningMove(b, side, R) < 0;
    },
    line: (b, m) => after(b, m, u => u.win < 0 && T.openRoutes(b, T.kingSquare(b), R).length > 0),
    capture: (b, m, best) => T.winningMove(b, side, R) < 0 && !T.forkSquares(b, T.kingSquare(b), R).length && after(b, best, u => u.caps.length > 0)
      && after(b, m, u => u.win < 0 && !u.caps.length && T.winningMove(b, 1 - side, R) < 0),
  };
  for (let g = 0; g < games; g++) {
    const b = T.startBoard(), moves = []; let planted = 0;
    for (let i = 0; i < plies; i++) {
      const me = i % 2, pick = T.choose(b, me, R, {depth: me === side ? 2 : 1, epsilon: me === side ? 0 : 0.5, rng});
      if (pick.move < 0) break;
      let a = pick.move, rec = {p: me, a, by: me === side ? "human" : "ai", t: i};
      if (me === side) {
        let value = pick.value;
        if (habit && Math.floor(i / 2) % every === every - 1) {
          const bad = T.rankMoves(b, me, R).filter(x => pick.value - x.v > 1.5 && habits[habit](b, x.m, pick.move));
          if (bad.length) { a = bad[0].m; value = bad[0].v; planted++; }
        }
        const loss = Math.max(0, pick.value - value);
        const rating = pick.value > W - 300 && value <= W - 300 || value < -W + 300 && pick.value >= -W + 300 ? "blunder" : loss <= 0.3 ? "best" : loss <= 1.5 ? "good" : loss <= 4 ? "inacc" : "mistake";
        rec = {...rec, a, best: pick.move, value, bestValue: pick.value, loss, rating, hint: false};
      }
      moves.push(rec);
      if (T.play(b, a, R).win >= 0) break;
    }
    if (drop) for (const k of drop) delete R[k];
    out.push({v: 1, id: "g" + g, startedAt: 1e12 + g, updatedAt: 1e12 + g, rules: R, humanPlayer: side, moves, planted});
  }
  return out;
}"""
ADVICE = """(T, L, games) => { const a = L.advise(games.map(L.readGame)); return {...a, advice: a.advice.map(x => ({...x, moment: {game: x.moment.game.id, ply: x.moment.ply, best: x.moment.best, board: [...x.moment.board]}}))}; }"""


@unittest.skipIf(NODE is None, "node is not installed")
class AdviceTests(unittest.TestCase):
    def play(self, **setup):
        return run_js(PLAYED, {"set": "historical", "side": 1, "habit": None, "games": 3, "plies": 24, "every": 2, "drop": None, **setup})

    def test_a_habit_is_found(self):
        practice = {"left": "save", "capture": "capture", "line": "block"}
        for habit, side in (("left", 1), ("capture", 1), ("line", 0)):
            games = self.play(habit=habit, side=side, **({"plies": 70, "games": 4} if habit == "line" else {"plies": 40, "every": 1} if habit == "capture" else {}))
            planted = sum(g["planted"] for g in games)
            self.assertGreaterEqual(planted, 3, habit)
            a = run_js(ADVICE, games)
            self.assertTrue(a["enough"])
            self.assertLessEqual(len(a["advice"]), 3)
            found = {x["key"]: x for x in a["advice"]}
            self.assertIn(habit, found, (habit, planted, list(found)))
            x = found[habit]
            self.assertEqual(x["game"], practice[habit])
            self.assertGreaterEqual(x["count"], 3)
            self.assertLessEqual(x["count"], planted)
            self.assertTrue(x["text"].startswith(f"{x['count']} times in "), x["text"])
            # The moment is a real one: that position in that game, a slip there, and a better move
            game = next(g for g in games if g["id"] == x["moment"]["game"])
            move = game["moves"][x["moment"]["ply"]]
            self.assertEqual((move["by"], move["best"]), ("human", x["moment"]["best"]))
            self.assertIn(move["rating"], ("inacc", "mistake", "blunder"))
            board = run_js("(T, L, {moves, rules}) => { const b = T.startBoard(); for (const m of moves) T.play(b, m, rules); return [...b]; }",
                           {"moves": [m["a"] for m in game["moves"][:x["moment"]["ply"]]], "rules": game["rules"]})
            self.assertEqual(board, x["moment"]["board"])
            costs = [y["cost"] for y in a["advice"]]
            self.assertEqual(costs, sorted(costs, reverse=True))

    def test_no_pattern_is_made_up(self):
        steady = self.play()
        a = run_js(ADVICE, steady)
        self.assertEqual((a["enough"], a["advice"]), (True, []))
        self.assertTrue(a["praise"])
        # One or two slips are not a habit
        few = [dict(g, id="few" + g["id"]) for g in self.play(habit="left", games=2, every=5)]
        self.assertEqual(sum(g["planted"] for g in few), 2)
        a = run_js(ADVICE, few + steady)
        self.assertEqual(a["advice"], [])
        # They are told as a one-off, with the real move
        one = a["single"]
        self.assertEqual((one["key"], one["game"]), ("left", "save"))
        self.assertIn("not a habit", one["text"])
        move = next(g for g in few if g["id"] == one["moment"]["game"]["id"])["moves"][one["moment"]["ply"]]
        self.assertEqual((move["by"], move["best"]), ("human", one["moment"]["best"]))
        self.assertNotEqual(move["a"], move["best"])
        # No games, or hardly any moves
        for games in ([], [dict(steady[0], moves=steady[0]["moves"][:8])], [dict(steady[0], moves=[])]):
            a = run_js(ADVICE, games)
            self.assertEqual((a["enough"], a["advice"], a["single"], a["praise"]), (False, [], None, None))

    def test_old_and_damaged_records(self):
        games = self.play(games=1)
        moves = games[0]["moves"]
        broken = [
            dict(games[0], moves=moves[:9] + [dict(moves[9], a=60 * 121 + 60)] + moves[10:]),            # a move nobody can play
            dict(games[0], moves=[dict(m, best=None, value=None, bestValue=None, loss=None) for m in moves]),
            dict(games[0], moves=[dict(m, best=14640, rating="mistake") for m in moves]),                 # a best move nobody can play
            dict(games[0], moves=[dict(m, best="<img>", rating="<b>") for m in moves]),
            {"id": "x"}, None,
        ]
        read = run_js("(T, L, games) => games.map(g => L.readGame(g).length)", broken)
        self.assertEqual(read[0], 4)
        self.assertEqual(read[1:4], [sum(m["by"] == "human" for m in moves)] * 3)
        self.assertEqual(read[4:], [0, 0])
        run_js(ADVICE, broken)
        old = {"kingCapture": "2_way_outside_throne", "edgeHostile": "king", "cornersHostile": True, "thronePassable": False, "kingArmed": True, "maxPlies": 500}
        self.assertGreater(run_js("(T, L, g) => L.readGame(g).length", dict(games[0], rules=old)), 3)

    def test_weaker_side_and_part_of_the_game(self):
        """advise() on made-up notes: 30 moves as each side, with the slips placed on purpose."""
        code = """(T, L, {slips}) => {
          const notes = [0, 1, 2, 3].map(g => Array.from({length: 30}, (_, i) => { const me = g % 2, slip = slips.includes(me + ":" + (i + 1));
            return {game: {id: "g" + g, startedAt: g, rules: T.PRESETS.historical, moves: []}, ply: 2 * i, own: i + 1, me, slip, cost: slip ? 5 : 0, rating: slip ? "mistake" : "best", kind: null, best: 1, board: [], chances: {}}; }));
          const a = L.advise(notes); return a.advice.map(x => [x.key, x.count, x.title, x.game]);
        }"""
        spread = [f"0:{i}" for i in (3, 6, 11, 14, 17, 22, 25, 28)]
        self.assertEqual(run_js(code, {"slips": spread}), [["side", 16, "Attacking is your weaker side", "block"]])
        late = [f"{s}:{i}" for s in (0, 1) for i in (22, 24, 26, 28)]
        self.assertEqual(run_js(code, {"slips": late}), [["phase", 16, "The end of the game", "save"]])
        self.assertEqual(run_js(code, {"slips": [f"{s}:{i}" for s in (0, 1) for i in (4, 12, 24)]}), [])


@unittest.skipIf(NODE is None, "node is not installed")
class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(PHONE, "index.html"), encoding="utf-8") as f:
            cls.page = f.read()

    def test_the_page_loads_the_lessons(self):
        self.assertIn('<script src="learn.js"></script>', self.page)
        self.assertLess(self.page.index('src="engine.js"'), self.page.index('src="learn.js"'))
        with open(os.path.join(PHONE, "learn.js"), encoding="utf-8") as f:
            self.assertNotRegex(f.read(), r"https?://")

    def test_the_title_stands_alone(self):
        self.assertNotIn("with a coach<", self.page)
        self.assertNotIn("saveChip", self.page)
        description = re.search(r'<meta name="claude:search" content="([^"]*)">', self.page).group(1)
        self.assertLess(len(description), 600)

    def test_the_scripts_parse_and_find_their_elements(self):
        scripts = re.findall(r"<script>(.*?)</script>", self.page, re.S)
        for script in scripts:
            out = subprocess.run([NODE, "--check", "-"], input=script, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
        ids = re.findall(r'\bid="([^"$]+)"', self.page)
        self.assertEqual(len(ids), len(set(ids)))
        made = {"moment"}  # numbered as the page makes them
        for name in set(re.findall(r'\$\("([\w-]+)"\)', self.page)) - made:
            self.assertIn(name, ids)


if __name__ == "__main__":
    unittest.main()
