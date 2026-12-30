"""
Tests for self-play training: the network's symmetry, the bookkeeping of games and
targets, and the loss.

Run with:  python -m unittest
"""
import ctypes
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from fast_engine import Engine, Rules
from game import HnefataflEnv
from graph_net import symmetries
from networks import build_network
from rules import RULE_SETS
from selfplay import Buffer, SelfPlay, held_back, losses, next_time, player_for, start_board
from tree_search import Forest, position_hash

CFG = {"games": 16, "full_share": 0.5, "full_sims": 12, "quick_sims": 4, "considered": 8, "c_scale": 0.25, "max_plies": 60,
       "rule_mix": {"historical": 1, "copenhagen": 1, "old_phone": 1, "random": 1}}
NETWORK = {"type": "graph", "channels": 16, "blocks": 1, "symmetric": True, "context": True, "rule_inputs": 16}


class SelfPlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        np.random.seed(0)
        cls.network = build_network(NETWORK)
        cls.rows, cls.games = cls.collect(SelfPlay(CFG, seed=0), 300)

    @classmethod
    def collect(cls, play, count):
        rows, games, player = [], [], player_for(cls.network)
        while len(rows) < count:
            r, g = play.step(player)
            rows, games = rows + r, games + g
        return rows, games

    def test_handicap_games_start_with_a_few_attackers_missing(self):
        cfg = CFG | {"rule_mix": {"historical": 1, "copenhagen": 1}, "handicap": {"historical": 0.5}}
        rows, games = self.collect(SelfPlay(cfg, seed=1), 600)
        some = [g for g in games if "left_out" in g]
        self.assertTrue(0 < len(some) < len(games))
        self.assertEqual({g["rules"] for g in some}, {"historical"})
        self.assertTrue(all(1 <= len(g["left_out"]) <= 4 for g in some))
        for game in games:  # and they replay to their result from there
            engine, board, player = Engine(RULE_SETS[game["rules"]]), start_board(), 0
            self.assertTrue((board[game.get("left_out", [])] == 1).all())
            board[game.get("left_out", [])] = 0
            results = []
            for action in game["moves"]:
                self.assertIn(action, engine.legal(board, player))
                results.append(engine.play(board, player, action))
                player = 1 - player
            self.assertFalse(any(results[:-1]))
            if results[-1]:  # (0 when the length or a repetition ended the game)
                self.assertEqual(results[-1], game["result"])

    def test_games_stop_once_the_search_is_sure_except_a_share(self):
        rule = {"at": 0.02, "moves": 3, "play_on": 0.3}  # an untrained network is seldom sure of anything
        rows, games = self.collect(SelfPlay(CFG | {"stop_when_sure": rule}, seed=2), 900)
        stopped = [g for g in games if g.get("stopped")]
        called = [g for g in games if "called" in g]
        self.assertTrue(stopped and called)
        self.assertFalse(any("called" in g for g in stopped))
        self.assertGreater(np.mean([g["plies"] for g in games if "stopped" not in g]), np.mean([g["plies"] for g in stopped]))
        for game in stopped:
            self.assertIn(game["result"], (1, 2))
            self.assertGreaterEqual(game["plies"], rule["moves"])
            if game["rules"] == "random":
                continue
            engine, board, player = Engine(RULE_SETS[game["rules"]]), start_board(), 0
            for action in game["moves"]:  # legal to the last move, and the game was still open
                self.assertIn(action, engine.legal(board, player))
                self.assertEqual(engine.play(board, player, action), 0)
                player = 1 - player
        self.assertFalse(any("stopped" in g or "called" in g for g in self.games))  # off unless asked for

    def test_being_sure_means_the_same_winner_several_times_in_a_row(self):
        play = SelfPlay(CFG | {"stop_when_sure": {"at": 0.9, "moves": 3, "play_on": 0.0}}, seed=2)
        def calls(values):  # as seen by the player to move, the attackers first
            play.sure[0] = 0
            out = []
            for k, v in enumerate(values):
                play.forest.out.value[0], play.table.players[0] = v, k % 2
                out.append(play._decided(0))
            return out
        self.assertEqual(calls([0.95, -0.95, 0.95, -0.95]), [0, 0, 1, 1])
        self.assertEqual(calls([-0.95, 0.95, -0.95]), [0, 0, 2])
        self.assertEqual(calls([0.95, -0.95, 0.5, -0.95, 0.95, -0.95]), [0, 0, 0, 0, 0, 1])
        self.assertEqual(calls([0.95, -0.95, -0.95, 0.95, -0.95]), [0, 0, 0, 0, 2])

    def test_finished_games_replay_to_their_recorded_result(self):
        """Through game.py, repetition included, under each game's own rules."""
        checked = set()
        for game in self.games:
            if game["rules"] == "random":
                continue
            env, info = HnefataflEnv(rule_config=RULE_SETS[game["rules"]]), {}
            env.reset()
            for k, action in enumerate(game["moves"]):
                _, _, over, _, info = env.step(action)
                self.assertNotIn("error", info)
                self.assertEqual(over, k + 1 == len(game["moves"]) and game["result"] != 0)
            self.assertEqual(1 if info["is_attacker_win"] else 2 if info["is_defender_win"] else 0, game["result"])
            self.assertEqual(game["plies"], len(game["moves"]))
            checked.add(game["rules"])
        self.assertEqual(checked, {"historical", "copenhagen", "old_phone"})

    def play_from(self, pieces, name):
        """Rows from games that begin at a given position, attacker to move."""
        play = SelfPlay(dict(CFG, rule_mix={name: 1}), seed=1)
        play.table.start = np.zeros(121, np.int8)
        for square, piece in pieces.items():
            play.table.start[square] = piece
        for g in range(CFG["games"]):
            play._new_game(g)
        play._begin()
        return self.collect(play, 60)[0]

    def test_targets_are_legal_and_results_are_from_the_movers_side(self):
        seen = set()
        # A king that a few attackers cannot hold, and one an attacker can trap.
        escape = self.play_from({38: 3, 100: 1, 103: 1, 45: 2}, "old_phone")
        trapped = self.play_from({48: 3, 47: 1, 16: 1, 104: 1, 97: 1, 80: 2}, "historical")
        for board, player, row, actions, probs, root, result in self.rows + escape + trapped:
            engine = Engine()
            engine.rules = Rules(*row.tolist())
            engine._r = ctypes.addressof(engine.rules)
            self.assertLessEqual(set(actions.tolist()), set(engine.legal(board, player).tolist()))
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
            self.assertTrue((np.diff(probs) <= 1e-7).all())
            wins = engine.winning(board, player)
            if wins:  # a won position: the search must know it and only suggest winning moves
                self.assertEqual((root, result), (1.0, 1.0))
                self.assertLessEqual(set(actions.tolist()), set(wins))
                seen.add(int(player))
        self.assertEqual(seen, {0, 1})

    def test_a_player_without_a_legal_move_loses_and_leaves_no_empty_target(self):
        # The defenders' only pieces are walled in at the edge; the attackers move first, then they are stuck.
        rows = self.play_from({60: 0, 5: 2, 4: 1, 6: 1, 16: 1, 60 + 3: 3, 62: 1, 64: 1, 52: 1, 74: 1, 100: 1}, "old_training")
        self.assertTrue(all(len(r[3]) and np.isfinite(r[4]).all() for r in rows))
        engine = Engine(RULE_SETS["old_training"])
        self.assertTrue(all(len(engine.legal(r[0], r[1])) for r in rows))

    def test_the_search_knows_about_repetition(self):
        """A defender who may not repeat must not choose the move that repeats."""
        board = start_board()  # quiet: no move here wins or loses at once
        engine, forest = Engine(RULE_SETS["historical"]), Forest(1, RULE_SETS["historical"])
        moves = engine.legal(board, 1)
        banned = []
        for action in moves[1:]:
            after = board.copy()
            engine.play(after, 1, action)
            banned.append(position_hash(after, 0))
        for hashes, allowed in ((banned, {int(moves[0])}), ([], set(moves.tolist()))):
            forest.set_twice(0, hashes)
            chosen = set()
            for _ in range(8):
                forest.start(board[None], np.array([1], np.int8), np.array([24], np.int32), 16, 1.0)
                player_for(self.network).run(forest)
                forest.finished()
                chosen.add(int(forest.out.action[0]))
            self.assertLessEqual(chosen, allowed)
        self.assertGreater(len(moves), 1)

    def test_loss_falls_when_training_on_a_batch_and_ignores_illegal_moves(self):
        buffer = Buffer(400)
        buffer.add(self.rows[:64])
        network = build_network(NETWORK)
        optimiser, idx = torch.optim.Adam(network.parameters(), lr=3e-3), np.arange(64)
        first = None
        for _ in range(60):
            policy, gap, value, _, _ = losses(network, buffer, idx, "cpu", None)
            first = first or (gap.item(), value.item())
            optimiser.zero_grad()
            (policy + value).backward()
            optimiser.step()
        self.assertGreater(gap.item(), -1e-4)  # a policy cannot beat its own target
        self.assertLess(gap.item(), 0.7 * first[0])
        self.assertLess(value.item(), 0.7 * first[1])

    def test_turning_the_training_positions_changes_nothing_for_a_symmetric_network(self):
        buffer = Buffer(400)
        buffer.add(self.rows[:64])
        plain = losses(self.network, buffer, np.arange(64), "cpu", None)
        turned = losses(self.network, buffer, np.arange(64), "cpu", symmetries())
        for a, b in zip(plain[:4], turned[:4]):
            self.assertAlmostEqual(a.item(), b.item(), places=4)

    def test_stopping_at_a_time_of_day(self):
        noon = time.mktime((2026, 12, 23, 12, 0, 0, 0, 0, -1))
        self.assertEqual(next_time("23:40", noon) - noon, 11 * 3600 + 40 * 60)
        self.assertEqual(next_time("11:59", noon) - noon, 24 * 3600 - 60)  # already past today

    def test_when_training_waits(self):
        mains = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t9%; charging"
        battery = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t{}%; discharging"
        cool, hot = "Note: No thermal warning level has been recorded", "CPU_Speed_Limit \t= 60"
        for power, heat, options, waits in ((mains, cool, {}, False), (mains, hot, {}, True), (battery.format(90), cool, {}, True),
                                            (battery.format(90), cool, {"any_power": True}, False), (battery.format(16), cool, {"any_power": True}, False),
                                            (battery.format(15), cool, {"any_power": True}, True), (battery.format(90), hot, {"any_power": True}, True),
                                            (mains, cool, {"any_power": True}, False)):
            answer = lambda command, **_: SimpleNamespace(stdout=power if command[-1] == "batt" else heat)
            with mock.patch("selfplay.subprocess.run", answer):
                self.assertEqual(bool(held_back(**options)), waits, (power, heat, options))

    def test_buffer_keeps_the_newest_and_restores(self):
        buffer = Buffer(10)
        rows = [(np.full(121, k % 4, np.int8), k % 2, np.zeros(14), np.array([k]), np.array([1.0]), 0.0, 1.0) for k in range(14)]
        buffer.add(rows)
        self.assertEqual(sorted(buffer.actions[:, 0].tolist()), list(range(4, 14)))
        other = Buffer(10)
        other.restore(buffer.state())
        other.add([(np.zeros(121, np.int8), 0, np.zeros(14), np.array([99]), np.array([1.0]), 0.0, 0.0)])
        self.assertEqual(sorted(other.actions[:, 0].tolist()), list(range(5, 14)) + [99])


if __name__ == "__main__":
    unittest.main()
