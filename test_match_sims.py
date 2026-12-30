"""Matches in which the two networks search different numbers of positions per move."""
import unittest

import torch

from fast_engine import Engine, SearchAgent
from networks import load_network
from rules import RULE_SETS
from selfplay import match, player_for, start_board


class Counting:
    """A network player that notes how many positions its searches looked at."""

    def __init__(self, player):
        self.player, self.searched = player, 0

    def run(self, forest):
        before = forest.evaluated
        result = self.player.run(forest)
        self.searched += forest.evaluated - before
        return result


class MatchSimsTests(unittest.TestCase):
    def play(self, **sizes):
        torch.manual_seed(0)
        network = load_network("models/S4_round155.pt")[0]
        mine, theirs = Counting(player_for(network)), Counting(player_for(network))
        match(mine, theirs, RULE_SETS["historical"], games=4, sims=8, seed=3, max_plies=12, **sizes)
        return mine.searched, theirs.searched

    def test_each_side_searches_its_own_number_of_positions(self):
        mine, theirs = self.play(rival_sims=32)
        self.assertGreater(theirs, 2 * mine)

    def test_equal_searches_unless_asked(self):
        mine, theirs = self.play()
        self.assertLess(max(mine, theirs), 1.5 * min(mine, theirs))
        self.assertEqual((mine, theirs), self.play(rival_sims=8))

    def test_the_record_holds_every_game_from_its_first_move(self):
        network, record = load_network("models/S4_round155.pt")[0], []
        attack, defend, _ = match(player_for(network), lambda rules, seed: SearchAgent(rules, depth=1, seed=seed), RULE_SETS["historical"], games=6, sims=4, seed=3, record=record)
        self.assertEqual(len(record), 6)
        for k, (moves, score) in enumerate(zip(record, [*attack, *defend])):
            engine, board, player, result = Engine(RULE_SETS["historical"]), start_board(), 0, 0
            self.assertEqual(moves[:2], record[k % 3][:2])  # each opening is played once from each side
            for action in moves:
                self.assertEqual(result, 0)
                self.assertIn(action, engine.legal(board, player))
                result, player = engine.play(board, player, action), 1 - player
            if result:
                self.assertEqual(score, float(result - 1 == (k >= 3)))


if __name__ == "__main__":
    unittest.main()
