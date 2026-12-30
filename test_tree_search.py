"""
Tests for the tree search: its proofs against brute force, and that searching helps.

Run with:  python -m unittest
"""
import unittest

import numpy as np

from fast_engine import Engine, SearchAgent
from game import HnefataflEnv
from tree_search import LMAX, Forest, HandEvaluator

RULES = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}


def start():
    env = HnefataflEnv(rule_config=RULES)
    env.reset()
    return env.board.copy()


def brute(engine, board, player, depth):
    """+1 if the player to move can force a win within `depth` moves of either side, -1 if it must lose, else 0."""
    if engine.winning(board, player):
        return 1
    if depth <= 1:
        return 0
    worst = -1
    for action in engine.legal(board, player):
        after = board.copy()
        result = engine.play(after, player, action)
        value = -1 if result else -brute(engine, after, 1 - player, depth - 1)
        if value == 1:
            return 1
        worst = max(worst, value)
    return worst


def tense_positions(count, seed=0):
    """Positions a few moves from the end of games between noisy players, where wins and losses are near."""
    engine, out, k = Engine(RULES), [], 0
    while len(out) < count:
        agent, board, player, line = SearchAgent(RULES, epsilon=0.3, seed=seed + k), start(), 0, []
        k += 1
        for _ in range(300):
            line.append((board.copy(), player))
            if engine.play(board, player, agent.move(board, player)):
                out += [line[-j] for j in (2, 3, 4) if len(line) > j]
                break
            player = 1 - player
    return out[:count]


class TreeSearchTests(unittest.TestCase):
    def test_proofs_agree_with_brute_force(self):
        positions = tense_positions(60)
        engine, forest = Engine(RULES), Forest(60, RULES, seed=1)
        r = forest.search([b for b, _ in positions], [p for _, p in positions], 200, HandEvaluator(RULES), considered=LMAX, noise=0.0)
        proven = {1: 0, -1: 0}
        for g, (board, player) in enumerate(positions):
            truth = brute(engine, board, player, 3)
            if r.exact[g]:
                proven[int(r.exact[g])] += 1
                if truth:
                    self.assertEqual(r.exact[g], truth)
            if truth == 1:  # a win within three moves must be found and played
                self.assertEqual(r.exact[g], 1)
                after = board.copy()
                if engine.play(after, player, r.action[g]) == 0:
                    self.assertEqual(brute(engine, after, 1 - player, 2), -1)
        self.assertGreater(min(proven.values()), 3)

    def test_policy_is_a_distribution_over_legal_moves(self):
        engine, forest = Engine(RULES), Forest(12, RULES)
        positions = tense_positions(12, seed=50)
        r = forest.search([b for b, _ in positions], [p for _, p in positions], 32, HandEvaluator(RULES))
        for g, (board, player) in enumerate(positions):
            legal, n = set(engine.legal(board, player).tolist()), r.count[g]
            self.assertLessEqual(set(r.actions[g, :n].tolist()), legal)
            self.assertIn(int(r.action[g]), legal)
            self.assertAlmostEqual(float(r.probs[g, :n].sum()), 1.0, places=4)
            self.assertLessEqual(abs(r.value[g]), 1.0)

    def test_exploring_finds_a_good_move_the_network_rules_out(self):
        """The network likes 8 moves and has all but ruled out another, which is in fact the best."""
        engine, n = Engine(RULES), 256
        board = start().reshape(-1)
        legal = engine.legal(board, 0)
        good = int(legal[40])
        def evaluate(boards, players, legal, count):
            logits = np.where(np.arange(legal.shape[1]) < 8, 0.0, -20.0) * np.ones((len(boards), 1))
            values = np.where((players == 1) & (boards[:, good % 121] == 1) & (boards[:, good // 121] == 0), -0.9, 0.0)
            return logits.astype(np.float32), values.astype(np.float32)
        weight = {}
        for share in (0.0, 0.25):
            forest = Forest(n, RULES, seed=4)
            forest.set_explore(share)
            r = forest.search(np.tile(board, (n, 1)), np.zeros(n), 32, evaluate)
            weight[share] = np.array([r.probs[g, :r.count[g]][r.actions[g, :r.count[g]] == good][0] for g in range(n)])
            rest = np.array([r.probs[g, :r.count[g]][8:].sum() for g in range(n)]) - weight[share]
            np.testing.assert_allclose([r.probs[g, :r.count[g]].sum() for g in range(n)], 1, atol=1e-4)
            self.assertLess(rest.max(), 0.05)  # the policy is not blurred by the moves that were only looked at
        self.assertLess(weight[0.0].max(), 1e-3)
        found = weight[0.25] > 0.03  # one search raises it from about 3e-10 to 0.05
        self.assertGreater(found.mean(), 0.03)  # 8 of the 16 places are free, for 108 moves
        self.assertTrue((weight[0.25][~found] < 1e-3).all())  # it was not tried in these

    def test_searching_more_plays_better(self):
        """64 simulations against 4, both sides, same evaluation."""
        engine, half = Engine(RULES), 20
        boards, players = np.stack([start().reshape(-1)] * 2 * half), np.zeros(2 * half, np.int8)
        many, few = Forest(2 * half, RULES, seed=2), Forest(2 * half, RULES, seed=3)
        strong = np.array([0] * half + [1] * half)  # which side searches more
        score, live = np.full(2 * half, 0.5), np.ones(2 * half, bool)
        for _ in range(200):
            for forest, sims, mine in ((many, 64, players == strong), (few, 4, players != strong)):
                r = forest.search(boards, players, np.where(live & mine, sims, 0), HandEvaluator(RULES), noise=0.3)
                for g in np.flatnonzero(live & mine):
                    result = engine.play(boards[g], int(players[g]), r.action[g])
                    if result:
                        live[g], score[g] = False, float((result - 1) == strong[g])
            players[live] = 1 - players[live]
            if not live.any():
                break
        self.assertGreater(score.mean(), 0.6)


if __name__ == "__main__":
    unittest.main()
