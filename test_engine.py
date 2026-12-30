"""
Checks engine.c against the Python reference: every legal move, capture, result,
winning move and heuristic score, over random and heuristic games under several
rule sets.

Run with:  python -m unittest
"""
import glob
import itertools
import json
import os
import random
import shutil
import subprocess
import unittest

import numpy as np

from fast_engine import Engine, SearchAgent, potential
from game import HnefataflEnv
from heuristics import attacker_potential, potential_for, winning_moves
from rules import COPENHAGEN, HISTORICAL, OLD_PHONE, OLD_TRAINING
from selfplay import start_board

TWO_WAY = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}
ALL_RULES = [dict(king_capture_mode=k, edge_is_anvil=e, corner_is_anvil=c)
             for k, e, c in itertools.product(("4_way", "2_way_always", "2_way_outside_throne"), (True, False), (True, False))]


# The rules of the phone game (phone/engine.js, DEFAULT_RULES), and one-off variations.
PHONE = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": "king", "corner_is_anvil": True,
         "throne_is_passable": False, "king_is_armed": True, "sandwich_is_fatal": False,
         "king_beside_throne_needs_all_sides": True}
OPTION_RULES = [PHONE] + [dict(TWO_WAY, **{key: PHONE[key]}) for key in
                          ("edge_is_anvil", "throne_is_passable", "king_is_armed", "sandwich_is_fatal",
                           "king_beside_throne_needs_all_sides")]


def result(info):
    return 1 if info["is_attacker_win"] else 2 if info["is_defender_win"] else 0


class EngineTests(unittest.TestCase):
    def walk(self, rules, games, player_factory=None):
        """Yields (env, engine, board, player, legal) at every position of some games."""
        env, engine = HnefataflEnv(rule_config=rules), Engine(rules)
        agent = player_factory(rules) if player_factory else None
        for _ in range(games):
            env.reset()
            done = False
            while not done:
                board, player = env.board.copy(), env.current_player
                legal = np.flatnonzero(env.valid_action_mask())
                yield env, engine, board, player, legal
                env.board[:], env.current_player = board, player
                action = agent.predict(env._get_obs())[0] if agent else random.choice(list(legal))
                _, _, terminated, truncated, info = env.step(int(action))
                after = board.copy()
                self.assertEqual(engine.play(after, player, action), result(info))
                np.testing.assert_array_equal(after, env.board)
                done = terminated or truncated

    def test_moves_captures_and_results_agree_under_every_rule_set(self):
        for k, rules in enumerate(ALL_RULES + OPTION_RULES):
            random.seed(k)
            for env, engine, board, player, legal in self.walk(rules, 3):
                if len(engine.legal(board, player)):
                    np.testing.assert_array_equal(engine.legal(board, player), legal)
                self.assertEqual(engine.winning(board, player), winning_moves(env))
                self.assertAlmostEqual(potential(board), attacker_potential(board), places=12)

    def test_a_king_held_on_his_throne_agrees(self):
        """Crowded positions around the throne, where his last guard can fall (Linnaeus, rule 10)."""
        rng, falls = np.random.default_rng(5), 0
        for k in range(400):
            rules = dict(HISTORICAL, guard_falls_beside_king=bool(k % 4))
            env, engine = HnefataflEnv(rule_config=rules), Engine(rules)
            env.reset()
            board = rng.choice([0, 1, 2], size=(11, 11), p=(0.8, 0.13, 0.07)).astype(env.board.dtype)
            board[5, 5] = 3
            for square in ((4, 5), (6, 5), (5, 4), (5, 6)):
                board[square] = rng.choice([0, 1, 2], p=(0.05, 0.7, 0.25))
            for action in engine.legal(board, 0):
                if action % 121 not in (38, 82, 58, 62) and rng.random() > 0.03:  # behind a guard, or a few others
                    continue
                env.board[:], env.current_player, env.positions_seen = board, 0, {}
                info = env.step(int(action))[4]
                after = board.copy()
                self.assertEqual(engine.play(after, 0, int(action)), result(info))
                np.testing.assert_array_equal(after, env.board)
                without = board.copy()
                Engine(dict(rules, guard_falls_beside_king=False)).play(without, 0, int(action))
                falls += bool((without != after).any())
        self.assertGreater(falls, 20)

    def test_every_legal_move_is_played_identically(self):
        for rules in (TWO_WAY, ALL_RULES[0], PHONE):
            random.seed(7)
            count = 0
            for env, engine, board, player, legal in self.walk(rules, 2, lambda r: SearchAgent(r, epsilon=0.3, seed=3)):
                count += 1
                if count % 5:
                    continue
                actions, scores, safe = engine.scores(board, player)
                for action, score, is_safe in zip(actions, scores, safe):
                    env.board[:], env.current_player, env.current_step = board, player, 0
                    _, _, _, _, info = env.step(int(action))
                    after = board.copy()
                    self.assertEqual(engine.play(after, player, action), result(info))
                    np.testing.assert_array_equal(after, env.board)
                    lost = result(info) == (2 if player == 0 else 1)
                    if lost:
                        self.assertEqual(score, -np.inf)
                    else:
                        self.assertAlmostEqual(score, potential_for(env.board, player), places=12)
                        if result(info) == 0:
                            self.assertEqual(is_safe, not winning_moves(env))

    def test_historical_and_tournament_rules_agree_with_game_py(self):
        """Random and sensible games under the complete rule sets, repetition aside (the C engine has no memory)."""
        ends = {}
        for name, rules in (("historical", HISTORICAL), ("copenhagen", COPENHAGEN)):
            rules = dict(rules, repetition="allowed")
            for k in range(14):
                random.seed(k)
                env, engine = HnefataflEnv(rule_config=rules), Engine(rules)
                agent = SearchAgent(rules, depth=1 + k % 2, evaluation="points", epsilon=(1.0, 0.15)[k % 2], seed=k)
                env.reset()
                for _ in range(300):
                    board, player = env.board.copy(), env.current_player
                    np.testing.assert_array_equal(engine.legal(board, player), np.flatnonzero(env.valid_action_mask()))
                    action = agent.move(board, player)
                    _, _, over, _, info = env.step(int(action))
                    self.assertEqual(engine.play(board, player, action), result(info))
                    np.testing.assert_array_equal(board, env.board)
                    if over:
                        break
                ends[name, result(info)] = ends.get((name, result(info)), 0) + 1
        # Hand-written attackers do not manage to surround a Copenhagen king; the crowded boards below cover that.
        self.assertTrue({("historical", 1), ("historical", 2), ("copenhagen", 2)} <= set(ends), ends)

    def crowded_position(self, rng):
        """A board built to make rings, forts and shieldwalls common, with the king often on the edge."""
        board = np.zeros((11, 11), dtype=np.int8)
        side = [(0, i) for i in range(11)] + [(1, i) for i in range(11)] + [(2, i) for i in range(11)]
        for square in side:
            board[square] = rng.choice((0, 0, 1, 2, 2))
        for r in range(3, 11):
            for c in range(11):
                board[r, c] = rng.choice((0, 0, 0, 0, 0, 1))
        board[0, 0] = board[0, 10] = board[10, 0] = board[10, 10] = board[5, 5] = 0
        board[rng.choice([(0, 3), (0, 5), (1, 4), (0, 7)])] = 3
        turns = rng.randrange(4)
        return np.ascontiguousarray(np.rot90(board, turns))

    def trap(self, rng):
        """A shieldwall or a king one move from capture, with pieces left out now and then. Returns (board, player, move)."""
        board = np.zeros((11, 11), dtype=np.int8)
        if rng.random() < 0.6:
            player, length, first = rng.randrange(2), rng.randint(2, 4), rng.randint(1, 5)
            mine, theirs = (1, 2) if player == 0 else (2, 1)
            for i in range(first, first + length):
                board[0, i] = theirs
                board[1, i] = mine if rng.random() < 0.93 else 0
            if first > 1 or rng.random() < 0.3:  # next to a corner, the corner can close the row
                board[0, first - 1] = mine if first > 1 else 0
            if player == 0 and rng.random() < 0.3:
                board[0, rng.randrange(first, first + length)] = 3
            elif player == 1 and rng.random() < 0.3:
                board[1, first] = 3
            else:
                board[8, 8] = 3
            board[6, first + length] = mine
            board[9, 2] = 1  # keeps both sides able to move
            start, end = (6, first + length), (0, first + length)
        else:
            player, (r, c) = 0, rng.choice([(3, 3), (5, 4), (5, 5), (4, 5), (7, 8), (2, 6), (1, 1), (0, 4), (6, 6)])
            around = [(r + a, c + b) for a, b in ((-1, 0), (0, -1), (0, 1)) if 0 <= r + a and (r + a, c + b) != (5, 5)]
            for square in around:
                board[square] = 1 if rng.random() < 0.93 else 0
            board[r, c], board[9, 1], board[10, 5] = 3, 2, 2  # a defender at the edge, so that no ring is closed
            end = (r + 1, c)
            if end == (5, 5) or board[end]:
                return self.trap(rng)
            start = (r + 1, next(k for k in ((c + 3) % 11, (c + 4) % 11) if board[r + 1, k] == 0 and (r + 1, k) != (5, 5)))
            low, high = sorted((start[1], c))
            if any(board[r + 1, k] for k in range(low, high + 1)):
                return self.trap(rng)
            board[start] = 1
        turns = rng.randrange(4)
        turn = lambda q: tuple(int(x) for x in np.argwhere(np.rot90(np.arange(121).reshape(11, 11), turns) == q[0] * 11 + q[1])[0])
        a, b = turn(start), turn(end)
        return np.ascontiguousarray(np.rot90(board, turns)), player, a[0] * 1331 + a[1] * 121 + b[0] * 11 + b[1]

    def test_rings_forts_and_shieldwalls_agree_on_crowded_boards(self):
        rng, rules = random.Random(5), dict(COPENHAGEN, repetition="allowed")
        env, engine, plain = HnefataflEnv(rule_config=rules), Engine(rules), Engine(dict(rules, shieldwall=False))
        env.reset()
        rows = forts = caught = 0
        for _ in range(700):
            start = self.crowded_position(rng)
            for player in (0, 1):
                legal = engine.legal(start, player)
                for action in rng.sample(legal.tolist(), min(6, len(legal))):
                    env.board[:], env.current_player, env.current_step = start, player, 0
                    _, _, _, _, info = env.step(int(action))
                    after = start.copy()
                    self.assertEqual(engine.play(after, player, action), result(info), msg=str(start))
                    np.testing.assert_array_equal(after, env.board)
                    king = np.argwhere(after == 3)
                    without = start.copy()
                    plain.play(without, player, action)
                    rows += not np.array_equal(after, without)  # only the shieldwall rule made this capture
                    forts += result(info) == 2 and not set(map(tuple, king)) & {(0, 0), (0, 10), (10, 0), (10, 10)}
                    caught += result(info) == 1
        self.assertGreater(forts, 40)
        # Shieldwalls and surrounded kings are rare by chance, so set them up, sometimes with a piece missing.
        kept = 0
        for _ in range(400):
            board, player, action = self.trap(rng)
            env.board[:], env.current_player, env.current_step = board, player, 0
            _, _, _, _, info = env.step(action)
            self.assertNotIn("error", info)
            after, without = board.copy(), board.copy()
            self.assertEqual(engine.play(after, player, action), result(info), msg=str(board))
            np.testing.assert_array_equal(after, env.board)
            plain.play(without, player, action)
            rows += not np.array_equal(after, without)
            caught += result(info) == 1
            kept += np.array_equal((after != 0).sum(), (board != 0).sum())
        self.assertGreater(min(rows, caught, kept), 40, (rows, caught, kept))
        # A ring needs its own set-up: one gap in a wall of attackers, and an attacker who can fill it.
        board = np.zeros((11, 11), dtype=np.int8)
        for i in range(2, 9):
            board[2, i] = board[8, i] = board[i, 2] = board[i, 8] = 1
        board[5, 5], board[4, 4], board[2, 5], board[0, 5] = 3, 2, 0, 1
        self.assertEqual(engine.play(board.copy(), 0, 5 * 121 + 2 * 11 + 5), 1)
        board[10, 0], board[1, 1] = 0, 2  # a defender outside: not shut in
        self.assertEqual(engine.play(board.copy(), 0, 5 * 121 + 2 * 11 + 5), 0)

    def test_the_third_repetition_loses_for_the_defenders(self):
        env = HnefataflEnv(rule_config=HISTORICAL)
        env.reset()
        there_and_back = [(0, 3, 0, 2), (3, 5, 3, 4), (0, 2, 0, 3), (3, 4, 3, 5)]
        for k in range(8):
            r1, c1, r2, c2 = there_and_back[k % 4]
            _, _, over, _, info = env.step(r1 * 1331 + c1 * 121 + r2 * 11 + c2)
            self.assertEqual(over, k == 7)
        self.assertEqual(result(info), 1)

    def test_old_rule_sets_match_the_names_used_before(self):
        for new, old in ((OLD_PHONE, PHONE), (OLD_TRAINING, TWO_WAY)):
            a, b = Engine(new).rules, Engine(old).rules
            self.assertEqual([getattr(a, f) for f, _ in a._fields_], [getattr(b, f) for f, _ in b._fields_])

    def test_agrees_with_the_phone_game(self):
        """The same games through phone/engine.js: moves, results, boards and evaluation."""
        node = shutil.which("node") or next(iter(glob.glob(os.path.expanduser("~/.nvm/versions/node/*/bin/node"))), None)
        if node is None:
            self.skipTest("node is not installed")
        script = """
            const T = require(process.argv[1]), games = JSON.parse(require('fs').readFileSync(0));
            console.log(JSON.stringify(games.map(moves => {
              const b = T.startBoard(); let side = 0;
              return moves.map(m => {
                const legal = T.legalMoves(b, side, T.DEFAULT_RULES).sort((x, y) => x - y);
                const score = T.evaluate(b, side, T.DEFAULT_RULES), win = T.winningMove(b, side, T.DEFAULT_RULES) >= 0;
                const u = T.play(b, m, T.DEFAULT_RULES); side = 1 - side;
                return {legal, score, win, result: u.win === 0 ? 1 : u.win === 1 ? 2 : 0, board: Array.from(b)};
              });
            })));"""
        env, engine, games, seen = HnefataflEnv(rule_config=PHONE), Engine(PHONE), [], []
        for seed in range(24):
            agent = SearchAgent(PHONE, epsilon=(1.0, 0.3)[seed % 2], seed=seed)
            env.reset()
            board, side, moves, record = env.board.copy(), 0, [], []
            for _ in range(300):
                legal = engine.legal(board, side)
                action = agent.move(board, side)
                entry = {"legal": legal.tolist(), "score": engine.points(board, side), "win": bool(engine.winning(board, side))}
                entry["result"] = engine.play(board, side, action)
                entry["board"] = board.reshape(-1).tolist()
                moves.append(int(action)); record.append(entry)
                side = 1 - side
                if entry["result"]:
                    break
            games.append(moves); seen.append(record)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phone", "engine.js")
        out = subprocess.run([node, "-e", script, path], input=json.dumps(games), capture_output=True, text=True, check=True)
        for ours, theirs in zip(seen, json.loads(out.stdout)):
            for a, b in zip(ours, theirs):
                self.assertAlmostEqual(a.pop("score"), b.pop("score"), places=9)
                self.assertEqual(a, b)
        self.assertEqual({r[-1]["result"] for r in seen} - {0}, {1, 2})

    def test_search_blocks_and_wins(self):
        board = np.zeros((11, 11), dtype=np.int8)
        board[5, 8], board[5, 7], board[2, 9], board[3, 5] = 3, 1, 1, 2
        for depth in (None, 1, 2, 3):
            self.assertEqual(SearchAgent(TWO_WAY, depth=depth, seed=1).move(board, 0), 2 * 1331 + 9 * 121 + 5 * 11 + 9)
        board = np.zeros((11, 11), dtype=np.int8)
        for (r, c), piece in {(3, 0): 3, (7, 0): 1, (2, 6): 1, (1, 8): 1, (6, 6): 2}.items():
            board[r, c] = piece
        for depth in (None, 1):
            action = SearchAgent(TWO_WAY, depth=depth, seed=1).move(board, 0)
            self.assertIn(action % 121, (11, 22))

    def test_players_with_a_style_follow_the_rules_and_differ(self):
        rng, picks = np.random.default_rng(4), {s: [] for s in ("points", "hunter", "rusher", "wall", "edge")}
        for rules in (HISTORICAL, COPENHAGEN):
            engine = Engine(rules)
            for g in range(8):
                board, player = start_board(), 0
                for t in range(40):
                    legal, wins = set(engine.legal(board, player).tolist()), engine.winning(board, player)
                    if t % 5 == 4:
                        for style, seen in picks.items():
                            action = SearchAgent(rules, depth=2, noise=0.0, seed=1, evaluation=style).move(board, player)
                            self.assertIn(action, legal)
                            if wins:  # a win at once comes before taste
                                self.assertIn(action, wins)
                            seen.append(action)
                    if engine.play(board, player, int(rng.choice(sorted(legal)))):
                        break
                    player = 1 - player
        for a in picks:
            for b in picks:
                if a < b:
                    self.assertGreater(np.mean(np.array(picks[a]) != np.array(picks[b])), 0.2, f"{a} and {b} play alike")


if __name__ == "__main__":
    unittest.main()
