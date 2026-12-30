"""
Tests for what the two desktop programs share (play.py): the rule sets on offer,
the rules in words, and the hand-written opponent.

Run with:  python -m unittest test_play
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import play
from game import HnefataflEnv
from rules import COPENHAGEN, HISTORICAL, OLD_PHONE, OLD_TRAINING

THERE_AND_BACK = [3 * 121 + 2, 3 * 1331 + 5 * 121 + 37, 2 * 121 + 3, 3 * 1331 + 4 * 121 + 38]


def after(rules, moves):
    env = HnefataflEnv(rule_config=rules)
    env.reset()
    for move in moves:
        _, _, over, _, _ = env.step(move)
        assert not over
    return env


class RuleChoiceTests(unittest.TestCase):
    def test_choices_are_the_rule_sets(self):
        self.assertEqual({name: rules for name, (_, _, rules) in play.RULE_CHOICES.items()},
                         {"historical": HISTORICAL, "copenhagen": COPENHAGEN, "old_training": OLD_TRAINING})
        self.assertEqual(next(iter(play.RULE_CHOICES)), "historical")

    def test_rules_in_words(self):
        historical, copenhagen, training, phone = map(play.describe_rules, (HISTORICAL, COPENHAGEN, OLD_TRAINING, OLD_PHONE))
        self.assertIn("King escapes at any edge square", historical)
        self.assertIn("Also: closed ring", historical)
        self.assertIn("King caught on all 4 sides", copenhagen)
        self.assertIn("Also: closed ring, shieldwall, edge fort", copenhagen)
        self.assertIn("The board edge captures every piece", training)
        self.assertIn("The board edge captures the king only", phone)
        self.assertNotIn("3rd repetition: defenders lose", training)


class HandWrittenPlayerTests(unittest.TestCase):
    def without_compiler(self, rules):
        with mock.patch.dict(sys.modules, {"fast_engine": None}), contextlib.redirect_stdout(io.StringIO()) as said:
            player = play.HandWrittenPlayer(rules)
        self.assertIn("simpler opponent", said.getvalue())
        self.assertEqual((player.record["name"], player.record["search"]), ("HeuristicAgent", None))
        return player

    def test_repetition_is_recognised(self):
        moves = THERE_AND_BACK * 2
        env = after(HISTORICAL, moves[:7])
        self.assertTrue(play.repeats(env, moves[7]))
        self.assertEqual(env.positions_seen, after(HISTORICAL, moves[:7]).positions_seen)    # looking does not count as playing
        self.assertFalse(play.repeats(env, 3 * 1331 + 4 * 121 + 3 * 11 + 3))
        self.assertFalse(play.repeats(after(OLD_TRAINING, moves[:7]), moves[7]))

    def test_neither_opponent_repeats_into_a_loss(self):
        moves = THERE_AND_BACK * 2
        env = after(HISTORICAL, moves[:7])
        for player in (play.HandWrittenPlayer(HISTORICAL), self.without_compiler(HISTORICAL)):
            for _ in range(5):
                action = player.move(env)
                self.assertTrue(env.valid_action_mask()[action])
                self.assertNotEqual(action, moves[7])

    def test_both_opponents_take_a_win_at_the_edge(self):
        env = after(HISTORICAL, [])
        env.board[:] = 0
        env.board[5, 3], env.board[8, 8], env.board[9, 9] = env.KING, env.DEFENDER, env.ATTACKER
        env.board[4, 3] = env.board[6, 3] = env.DEFENDER
        env.current_player = 1
        for player in (play.HandWrittenPlayer(HISTORICAL), self.without_compiler(HISTORICAL)):
            trial = after(HISTORICAL, [])
            trial.board[:], trial.current_player = env.board, 1
            _, _, over, _, info = trial.step(player.move(env))
            self.assertTrue(over and info["is_defender_win"])

    def test_a_whole_game_between_two_of_them(self):
        env, player = after(HISTORICAL, []), play.HandWrittenPlayer(HISTORICAL)
        over = truncated = False
        while not (over or truncated):
            _, _, over, truncated, info = env.step(player.move(env))
        self.assertNotIn("error", info)
        self.assertTrue(np.isin(env.board, (0, 1, 2, 3)).all())


class SelfPlayPlayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.version = play.Version("S2", 90, os.path.join(os.path.dirname(os.path.abspath(play.__file__)), "models", "S2_round90.pt"))

    def test_versions_are_found_oldest_first(self):
        with tempfile.TemporaryDirectory() as folder:
            for path in ("runs/selfplay_S2/net_00030.pt", "runs/selfplay_S1/net_00005.pt", "runs/selfplay_S1/latest.pt", "runs/warm/S1.pt",
                         "models/S2_round90.pt", "models/S2_round30.pt"):
                os.makedirs(os.path.dirname(os.path.join(folder, path)), exist_ok=True)
                open(os.path.join(folder, path), "w").close()
            versions = play.self_play_versions(folder)
            self.assertEqual([v.id for v in versions], ["S1@0", "S1@5", "S2@30", "S2@90"])
            self.assertTrue(versions[2].path.endswith("net_00030.pt"))
            self.assertEqual(play.self_play_versions(os.path.join(folder, "nowhere")), [])

    def test_moves_are_legal_and_do_not_repeat_into_a_loss(self):
        moves = THERE_AND_BACK * 2
        env = after(HISTORICAL, moves[:7])
        for look_ahead in (1, 64):
            for _ in range(5):
                action = play.SelfPlayPlayer(self.version, HISTORICAL, look_ahead).move(env)
                self.assertTrue(env.valid_action_mask()[action])
                self.assertNotEqual(action, moves[7])

    def test_a_whole_game_under_each_rule_set(self):
        for rules in (HISTORICAL, COPENHAGEN, OLD_TRAINING):
            env, network, other = after(rules, []), play.SelfPlayPlayer(self.version, rules, 16), play.HandWrittenPlayer(rules)
            over = truncated = False
            while not (over or truncated):
                player = network if env.current_player == 0 else other
                action = player.move(env)
                self.assertTrue(env.valid_action_mask()[action])
                _, _, over, truncated, info = env.step(action)
            self.assertNotIn("error", info)


if __name__ == "__main__":
    unittest.main()
