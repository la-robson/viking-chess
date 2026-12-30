"""
Checks the rules, the evaluation and the player of the phone page (phone/engine.js)
against the C engine and game.py, which are the specification, for every rule set
the page offers. Needs node; the tests are skipped without it.

Run with:  python -m unittest test_phone_rules
"""
import glob
import json
import os
import random
import shutil
import subprocess
import unittest

import numpy as np

import test_engine
from fast_engine import Engine, SearchAgent
from game import HnefataflEnv
from game_log import _outcome, phone_rules, rule_config_from_phone, rule_set_name
from rules import COPENHAGEN, HISTORICAL, OLD_PHONE, OLD_TRAINING, random_rules

ENGINE_JS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phone", "engine.js")
NODE = shutil.which("node") or next(iter(sorted(glob.glob(os.path.expanduser("~/.nvm/versions/node/*/bin/node")))[::-1]), None)
RULES = {"historical": HISTORICAL, "copenhagen": COPENHAGEN, "old_phone": OLD_PHONE}
# A rules object as it was saved before the newer rules existed
SAVED_SHAPE = {"kingCapture": "2_way_outside_throne", "edgeHostile": "king", "cornersHostile": True, "thronePassable": False,
               "kingArmed": True, "maxPlies": 500}


def run_js(code, data):
    """Runs `code` (a function of the engine T and the data) in node and returns its result."""
    script = ("const T = require(process.argv[1]), data = JSON.parse(require('fs').readFileSync(0));"
              f"console.log(JSON.stringify(({code})(T, data)));")
    out = subprocess.run([NODE, "-e", script, ENGINE_JS], input=json.dumps(data), capture_output=True, text=True)
    if out.returncode:
        raise AssertionError(out.stderr)
    return json.loads(out.stdout)


# Plays each game and notes what the engine says at every position.
WALK = """(T, games) => games.map(({rules, board, side, moves}) => {
  const b = board ? Int8Array.from(board) : T.startBoard();
  return moves.map(m => {
    const legal = T.legalMoves(b, side, rules).sort((x, y) => x - y), score = T.evaluate(b, side, rules);
    const total = T.features(b, side, rules).total, before = Array.from(b);
    const undo = T.play(b, m, rules), after = Array.from(b);
    T.unplay(b, undo);
    if (b.join() !== before.join()) throw new Error("unplay does not restore the board");
    T.play(b, m, rules);
    side = 1 - side;
    return {legal, score, total, board: after, result: undo.win === 0 ? 1 : undo.win === 1 ? 2 : 0, how: undo.how};
  });
})"""


@unittest.skipIf(NODE is None, "node is not installed")
class PhoneRulesTests(unittest.TestCase):
    def compare(self, games, seen):
        """`seen` holds the C engine's notes for the same games. Returns how the games ended, by the phone's words."""
        ends = {}
        for game, ours, theirs in zip(games, seen, run_js(WALK, games), strict=True):
            for ply, (a, b) in enumerate(zip(ours, theirs, strict=True)):
                where = (game["rules"].get("preset"), ply, game["moves"][ply])
                self.assertEqual(a["legal"], b["legal"], where)
                self.assertAlmostEqual(a["score"], b["score"], places=9, msg=where)
                self.assertAlmostEqual(a["score"], b["total"], places=9, msg=where)
                self.assertEqual((a["board"], a["result"]), (b["board"], b["result"]), where)
                self.assertEqual(bool(b["how"]), bool(b["result"]), where)
            how = theirs[-1]["how"]
            ends[how] = ends.get(how, 0) + 1
        return ends

    def note(self, engine, board, side, action):
        """Plays on `board` in place and returns the C engine's notes."""
        entry = {"legal": engine.legal(board, side).tolist(), "score": engine.points(board, side)}
        entry["result"] = engine.play(board, side, action)
        entry["board"] = board.reshape(-1).tolist()
        return entry

    def games(self, rules, number, phone=None, plies=160):
        """Random and sensible games through the C engine, with its notes."""
        engine, games, seen = Engine(rules), [], []
        start = HnefataflEnv().reset()[0]["board"]
        for seed in range(number):
            agent = SearchAgent(rules, depth=1 + seed % 2, evaluation="points", epsilon=(1.0, 0.25, 0.6)[seed % 3], seed=seed)
            board, side, moves, record = start.copy(), 0, [], []
            for _ in range(plies):
                action = agent.move(board, side)
                record.append(self.note(engine, board, side, action))
                moves.append(int(action))
                side = 1 - side
                if record[-1]["result"] or not len(engine.legal(board, side)):
                    break
            games.append({"rules": phone or phone_rules(rules), "side": 0, "moves": moves})
            seen.append(record)
        return games, seen

    def test_presets_are_the_rule_sets_of_rules_py(self):
        presets = run_js("(T) => T.PRESETS", None)
        self.assertEqual(presets, {name: phone_rules(rules) for name, rules in RULES.items()})
        for name, rules in RULES.items():
            self.assertEqual(rule_config_from_phone(presets[name]), rules)
            self.assertEqual(rule_set_name(rules), name)
        self.assertEqual(run_js("(T) => T.DEFAULT_RULES", None), SAVED_SHAPE)
        self.assertEqual(rule_config_from_phone(SAVED_SHAPE), OLD_PHONE)
        self.assertEqual((rule_set_name(OLD_TRAINING), rule_set_name({"escape": "edge"})), ("old_training", "custom"))

    def test_whole_games_agree_at_every_ply(self):
        ends = {name: self.compare(*self.games(rules, 30)) for name, rules in RULES.items()}
        self.assertGreater(ends["historical"].get("escaped", 0), 5, ends)
        self.assertGreater(ends["historical"].get("captured", 0), 2, ends)
        self.assertGreater(ends["copenhagen"].get("escaped", 0), 5, ends)
        self.assertGreater(ends["old_phone"].get("captured", 0), 2, ends)

    def test_saved_games_keep_their_rules(self):
        """A rules object without the newer keys plays as OLD_PHONE."""
        self.compare(*self.games(OLD_PHONE, 20, phone=SAVED_SHAPE))

    def test_custom_rules_agree_too(self):
        rng = np.random.default_rng(4)
        for _ in range(20):  # the page has no switch for these two options
            rules = dict(random_rules(rng), king_beside_throne_needs_all_sides=True, sandwich_is_fatal=False)
            self.compare(*self.games(rules, 3, plies=80))

    def test_shieldwalls_forts_and_rings_agree(self):
        """Set-up positions: the special wins and captures are too rare in ordinary games."""
        rng, setups = random.Random(11), test_engine.EngineTests("trap")
        for name, rules in RULES.items():
            engine, plain = Engine(rules), Engine(dict(rules, shieldwall=False))
            games, seen, walls = [], [], 0

            def add(board, side, action):
                if action not in engine.legal(board, side):
                    return  # a set-up move across the throne, where that is not allowed
                if engine.play(board.copy(), side, action) == 0 and rng.random() < 0.3:  # and one ply more
                    after = board.copy()
                    first = self.note(engine, after, side, action)
                    replies = engine.legal(after, 1 - side)
                    if len(replies):
                        reply = int(rng.choice(replies.tolist()))
                        games.append({"rules": phone_rules(rules), "board": board.reshape(-1).tolist(), "side": side,
                                      "moves": [int(action), reply]})
                        seen.append([first, self.note(engine, after, 1 - side, reply)])
                        return
                games.append({"rules": phone_rules(rules), "board": board.reshape(-1).tolist(), "side": side, "moves": [int(action)]})
                seen.append([self.note(engine, board.copy(), side, action)])

            for _ in range(500):
                board, side, action = setups.trap(rng)
                if rules["escape"] == "edge" and any(3 in line for line in (board[0], board[-1], board[:, 0], board[:, -1])):
                    continue  # impossible in play: the king has already won there
                add(board, side, action)
                a, b = board.copy(), board.copy()
                engine.play(a, side, action), plain.play(b, side, action)
                walls += not np.array_equal(a, b)
                board = setups.crowded_position(rng)
                if rules["escape"] == "corner":  # nor these, with the king on the edge
                    for side in (0, 1):
                        legal = engine.legal(board, side).tolist()
                        for action in rng.sample(legal, min(3, len(legal))):
                            add(board, side, action)
            for board, action in self.rings(rng, 150):
                add(board, 0, action)
            ends = self.compare(games, seen)
            self.assertGreater(ends.get("captured", 0), 40, (name, ends))
            if name != "old_phone":
                self.assertGreater(ends.get("ring", 0), 40, (name, ends))
            if name == "copenhagen":
                self.assertGreater(min(walls, ends.get("fort", 0)), 40, (name, ends, walls))

    def rings(self, rng, number):
        """Walls of attackers with one gap and an attacker who can fill it, some with a second gap or a defender outside."""
        for _ in range(number):
            low, high = rng.randint(1, 3), rng.randint(7, 9)
            board = np.zeros((11, 11), dtype=np.int8)
            for i in range(low, high + 1):
                board[low, i] = board[high, i] = board[i, low] = board[i, high] = 1
            for r, c in ((low, low), (low, high), (high, low), (high, high)):  # corners of the ring are not needed
                board[r, c] = rng.randint(0, 1)
            board[rng.choice([(4, 5), (5, 5), (5, 4), (6, 6)])] = 3
            for _ in range(rng.randint(0, 4)):
                square = rng.randint(low + 1, high - 1), rng.randint(low + 1, high - 1)
                if board[square] == 0 and square != (5, 5):
                    board[square] = 2
            gap = rng.randint(low + 1, high - 1)
            board[low, gap], board[0, gap] = 0, 1
            if rng.random() < 0.2:
                board[high, rng.randint(low + 1, high - 1)] = 0
            if rng.random() < 0.2:
                board[10, 5] = 2
            yield board, gap * 121 + low * 11 + gap

    def test_the_last_guard_agrees(self):
        """Crowded positions around a king on his throne (Linnaeus, rule 10)."""
        rng, falls = np.random.default_rng(8), 0
        rules = RULES["historical"]
        engine, without, games, seen = Engine(rules), Engine(dict(rules, guard_falls_beside_king=False)), [], []
        for _ in range(150):
            board = rng.choice([0, 1, 2], size=(11, 11), p=(0.8, 0.13, 0.07)).astype(np.int8)
            board[5, 5] = 3
            for square in ((4, 5), (6, 5), (5, 4), (5, 6)):
                board[square] = rng.choice([0, 1, 2], p=(0.05, 0.7, 0.25))
            for action in engine.legal(board, 0):
                a, b = board.copy(), board.copy()
                engine.play(a, 0, int(action)), without.play(b, 0, int(action))
                changed = bool((a != b).any())
                if changed or rng.random() < 0.05:
                    falls += changed
                    games.append({"rules": phone_rules(rules), "board": board.reshape(-1).tolist(), "side": 0, "moves": [int(action)]})
                    seen.append([self.note(engine, board.copy(), 0, int(action))])
        self.compare(games, seen)
        self.assertGreater(falls, 10)

    def test_a_ring_in_a_real_game(self):
        """The attackers walk to a diamond around the middle while the defenders shuffle inside it."""
        moves = [510, 7575, 754, 5855, 13886, 6101, 14130, 7187, 5370, 5867, 8054, 7087, 6586, 8407, 9270, 8795, 4029, 7075, 9397, 10003, 5243,
                 4637, 10611]
        for rules in (HISTORICAL, dict(COPENHAGEN, throne_is_passable=False)):
            env = HnefataflEnv(rule_config=rules)
            env.reset()
            for k, move in enumerate(moves):
                _, _, over, _, info = env.step(move)
                self.assertEqual(over, k == len(moves) - 1)
            self.assertEqual((_outcome(env, info, over)["reason"], info["is_attacker_win"]), ("encircled", 1.0))
            hows = run_js("""(T, {rules, moves}) => { const b = T.startBoard(); return moves.map(m => T.play(b, m, rules).how); }""",
                          {"rules": phone_rules(rules), "moves": moves})
            self.assertEqual(hows, [""] * (len(moves) - 1) + ["ring"])

    def test_the_page_offers_the_presets(self):
        with open(os.path.join(os.path.dirname(ENGINE_JS), "index.html"), encoding="utf-8") as f:
            page = f.read()
        for name in RULES:
            self.assertIn(f'["{name}", "', page)
        self.assertIn("pendingRules = T.PRESETS.historical;", page)

    def test_a_winning_move_is_always_found(self):
        """winningMove() against trying every move, rings and forts included."""
        rng, setups = random.Random(3), test_engine.EngineTests("trap")
        for name, rules in RULES.items():
            engine, jobs, expected = Engine(rules), [], []
            boards = [(setups.crowded_position(rng), side) for side in (0, 1) for _ in range(60 if rules["escape"] == "corner" else 0)]
            boards += [(board, 0) for board, _ in self.rings(rng, 40)] + [setups.trap(rng)[:2] for _ in range(60)]
            for board, side in boards:
                wins = {int(a) for a in engine.legal(board, side) if engine.play(board.copy(), side, a) == side + 1}
                jobs.append({"rules": phone_rules(rules), "board": board.reshape(-1).tolist(), "side": side})
                expected.append(wins)
            found = run_js("""(T, jobs) => jobs.map(({rules, board, side}) => {
                const b = Int8Array.from(board), m = T.winningMove(b, side, rules);
                const best = T.legalMoves(b, side, rules).length ? T.choose(b, side, rules, {depth: 2}) : {move: -1, value: 0};
                return [m, best.move, best.value, T.howItEnds(b, best.move, rules)];
            })""", jobs)
            for wins, (move, chosen, value, how) in zip(expected, found, strict=True):
                self.assertEqual(move >= 0, bool(wins), name)
                if wins:
                    self.assertIn(move, wins)
                    self.assertIn(chosen, wins)
                    self.assertEqual((value, bool(how)), (1000, True))

    def test_repetition_is_counted_like_game_py(self):
        rng = random.Random(2)
        for rules in (HISTORICAL, COPENHAGEN, OLD_PHONE):
            env, games, seen = HnefataflEnv(rule_config=rules), [], []
            for _ in range(20):
                env.reset()
                moves, counts, over = [], [], False
                shuffles = {0: [((0, 3), (0, 2)), ((3, 0), (2, 0))], 1: [((3, 5), (3, 4)), ((5, 3), (4, 3))]}
                while not over and len(moves) < 60:
                    a, b = rng.choice(shuffles[env.current_player])
                    (r1, c1), (r2, c2) = (a, b) if env.board[a] else (b, a)
                    moves.append(r1 * 1331 + c1 * 121 + r2 * 11 + c2)
                    player = env.current_player
                    _, _, over, _, info = env.step(moves[-1])
                    counts.append(env.positions_seen.get((env.board.tobytes(), 1 - player), 1))
                games.append({"rules": phone_rules(rules), "moves": moves})
                seen.append((counts, over))
            for (counts, over), theirs in zip(seen, run_js(
                    "(T, games) => games.map(({rules, moves}) => moves.map((_, i) => T.repetition(moves.slice(0, i + 1), rules).count))", games), strict=True):
                self.assertEqual(over, rules is not OLD_PHONE)
                if over:
                    self.assertEqual(counts, theirs)
                    self.assertEqual((theirs[-1], max(theirs[:-1])), (3, 2))
                else:
                    self.assertEqual(set(theirs), {1})  # not counted where repetition is allowed

    def test_nobody_repeats_into_a_loss(self):
        """Two moves there and back, twice: the defenders must now deviate, and the attackers may repeat to win."""
        there_and_back = [0 * 121 + 3 * 121 + 2, 3 * 1331 + 5 * 121 + 37, 2 * 121 + 3, 3 * 1331 + 4 * 121 + 38]
        code = """(T, {moves, rules}) => {
            const b = T.startBoard(); let side = 0;
            for (const m of moves) { T.play(b, m, rules); side = 1 - side; }
            const {twice} = T.repetition(moves, rules), losing = T.legalMoves(b, side, rules).filter(m => T.repeats(b, m, rules, twice));
            const picks = [];
            for (let i = 0; i < 12; i++) picks.push(T.choose(b, side, rules, {depth: 1 + i % 2, epsilon: i < 6 ? 0 : 1, twice}).move);
            const ranked = T.rankMoves(b, side, rules, twice), line = losing.length ? T.line(b, losing[0], side, rules, twice) : null;
            return {side, losing, picks, values: losing.map(m => ranked.find(x => x.m === m).v), line, win: T.winningMove(b, side, rules, twice)};
        }"""
        for rules in (HISTORICAL, COPENHAGEN):
            moves = there_and_back * 2
            defender = run_js(code, {"moves": moves[:7], "rules": phone_rules(rules)})   # one more step back would be the third time
            self.assertEqual((defender["side"], defender["losing"], defender["values"]), (1, [moves[7]], [-1000]))
            self.assertNotIn(moves[7], defender["picks"])
            self.assertIn("third time, which loses", defender["line"]["ending"])
            attacker = run_js(code, {"moves": moves[:6], "rules": phone_rules(rules)})
            self.assertEqual((attacker["side"], attacker["losing"]), (0, []))
            # The defenders vary, and the attackers get back to a position seen twice: that wins for them.
            moves = there_and_back + there_and_back[:3] + [5 * 1331 + 3 * 121 + 47, there_and_back[0], 4 * 1331 + 3 * 121 + 58]
            attacker = run_js(code, {"moves": moves, "rules": phone_rules(rules)})
            self.assertEqual((attacker["win"], attacker["losing"], attacker["values"]), (there_and_back[2], [there_and_back[2]], [1000]))
            self.assertEqual(set(attacker["picks"][:6]), {there_and_back[2]})
            self.assertIn("third time and you win", attacker["line"]["ending"])
        allowed = run_js(code, {"moves": (there_and_back * 2)[:7], "rules": phone_rules(OLD_PHONE)})
        self.assertEqual(allowed["losing"], [])

    def test_a_king_without_weapons_does_not_capture(self):
        """He used to, when he moved. Games saved without a preset keep that, so that they replay unchanged."""
        board = np.zeros(121, dtype=int)
        board[[3 * 11 + 3, 3 * 11 + 5, 7 * 11 + 4, 10 * 11 + 9]] = 1, 2, 3, 2
        board[3 * 11 + 3], board[3 * 11 + 2], board[3 * 11 + 5] = 1, 2, 0
        move = (7 * 11 + 4) * 121 + 3 * 11 + 4   # the king lands beside the attacker, a defender on its far side
        results = run_js("""(T, {board, move, all}) => all.map(rules => { const b = Int8Array.from(board); return T.play(b, move, rules).caps.length; })""",
                         {"board": board.tolist(), "move": move, "all": [
                             {**phone_rules(OLD_PHONE), "preset": "custom", "kingArmed": False}, phone_rules(OLD_PHONE),
                             {**SAVED_SHAPE, "kingArmed": False}]})
        self.assertEqual(results, [0, 1, 1])


if __name__ == "__main__":
    unittest.main()
