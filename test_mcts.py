"""
Tests for the MCTS module and for action masking in the PPO policy.

Run with:  python -m unittest
"""
import unittest

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from game import HnefataflEnv
from mcts import MCTS, Node, evaluate_state

EMPTY, ATTACKER, DEFENDER, KING = 0, 1, 2, 3
TWO_WAY = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}
NO_ANVILS = {"king_capture_mode": "4_way", "edge_is_anvil": False, "corner_is_anvil": False}


def encode(r1, c1, r2, c2):
    """Flat action index for moving the piece on (r1, c1) to (r2, c2)."""
    return r1 * 11**3 + c1 * 11**2 + r2 * 11 + c2


def make_position(player, pieces, rule_config=None):
    """An environment with only `pieces` ({(row, col): piece}) on the board and `player` to move."""
    env = HnefataflEnv(rule_config=rule_config)
    env.reset()
    env.board[:] = EMPTY
    for (r, c), piece in pieces.items():
        env.board[r, c] = piece
    env.current_player = player
    return env


def uniform_evaluator(model, obs, mask):
    """Stand-in for a network: every legal move equally likely, every position valued 0."""
    return mask / mask.sum(), 0.0


# Attacker to move. The king on (5, 8) has an attacker on (5, 7); moving the attacker
# on (2, 9) down to (5, 9) completes the sandwich and wins. No other move wins.
KING_CAPTURE_PIECES = {
    (5, 8): KING, (5, 7): ATTACKER, (2, 9): ATTACKER, (8, 2): ATTACKER, (2, 2): ATTACKER,
    (7, 7): ATTACKER, (3, 5): DEFENDER, (6, 4): DEFENDER, (8, 8): DEFENDER,
}
KING_CAPTURE_MOVE = encode(2, 9, 5, 9)


class SearchTests(unittest.TestCase):
    def test_attacker_finds_one_move_king_capture(self):
        env = make_position(0, KING_CAPTURE_PIECES, TWO_WAY)
        search = MCTS(None, None, evaluate_fn=uniform_evaluator)
        self.assertEqual(search.search(env, 200), KING_CAPTURE_MOVE)

    def test_defender_finds_one_move_corner_escape(self):
        env = make_position(1, {(3, 0): KING, (6, 6): DEFENDER, (9, 4): ATTACKER, (2, 7): ATTACKER})
        search = MCTS(None, None, evaluate_fn=uniform_evaluator)
        self.assertEqual(search.search(env, 200), encode(3, 0, 0, 0))

    def test_attacker_blocks_a_one_move_corner_escape(self):
        # The king on (2, 0) threatens to reach the corner (0, 0). The only defence is
        # to put the attacker from (1, 6) on (1, 0), which takes a two-ply search to see.
        env = make_position(0, {(2, 0): KING, (5, 0): ATTACKER, (1, 6): ATTACKER}, NO_ANVILS)
        search = MCTS(None, None, evaluate_fn=uniform_evaluator)
        self.assertEqual(search.search(env, 1500), encode(1, 6, 1, 0))

    def test_search_does_not_modify_the_environment(self):
        env = make_position(0, KING_CAPTURE_PIECES, TWO_WAY)
        board_before = env.board.copy()
        MCTS(None, None, evaluate_fn=uniform_evaluator).search(env, 50)
        np.testing.assert_array_equal(env.board, board_before)
        self.assertEqual(env.current_player, 0)

    def test_backpropagation_flips_sign_at_every_level(self):
        root, child, grandchild = Node(0, 0), Node(0, 1), Node(0, 0)
        MCTS(None, None)._backpropagate([root, child, grandchild], 1.0)
        self.assertEqual((root.value(), child.value(), grandchild.value()), (1.0, -1.0, 1.0))
        self.assertEqual((root.visit_count, child.visit_count, grandchild.visit_count), (1, 1, 1))

    def test_parent_prefers_the_child_that_is_bad_for_the_opponent(self):
        parent = Node(0, 0)
        parent.visit_count = 2
        good, bad = Node(0.5, 1), Node(0.5, 1)
        good.visit_count, good.value_sum = 1, -1.0  # the opponent to move is losing
        bad.visit_count, bad.value_sum = 1, 1.0     # the opponent to move is winning
        parent.children = {7: bad, 9: good}
        action, child = MCTS(None, None)._select_child(parent)
        self.assertEqual(action, 9)
        self.assertIs(child, good)


class PolicyNetworkTests(unittest.TestCase):
    """The same checks with a real (untrained) MaskablePPO network in the loop."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = MaskablePPO("MultiInputPolicy", HnefataflEnv(), n_steps=16, device="cpu", seed=0)

    def test_illegal_moves_get_zero_probability(self):
        env = HnefataflEnv()
        obs, _ = env.reset()
        mask = env.valid_action_mask()
        probs, value = evaluate_state(self.model, obs, mask)
        self.assertEqual(probs.shape, (11**4,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
        self.assertEqual(float(probs[mask == 0].sum()), 0.0)
        self.assertIsInstance(value, float)

    def test_search_with_a_network_finds_one_move_king_capture(self):
        env = make_position(0, KING_CAPTURE_PIECES, TWO_WAY)
        search = MCTS(self.model, self.model)
        self.assertEqual(search.search(env, 300), KING_CAPTURE_MOVE)

    def test_zero_simulations_falls_back_to_the_policy(self):
        env = HnefataflEnv()
        env.reset()
        action = MCTS(self.model, self.model).search(env, 0)
        self.assertEqual(env.valid_action_mask()[int(action)], 1)


if __name__ == "__main__":
    unittest.main()
