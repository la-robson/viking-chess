"""
Tests for the rules engine in game.py.

These pin down the rules as this environment implements them, including the places
where they differ from Copenhagen Hnefatafl (see README.md).

Run with:  python -m unittest
"""
import unittest

import numpy as np

from game import HnefataflEnv
from rules import COPENHAGEN, HISTORICAL

EMPTY, ATTACKER, DEFENDER, KING = 0, 1, 2, 3
TWO_WAY = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}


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


class StartingPositionTests(unittest.TestCase):
    def test_piece_counts_and_first_player(self):
        env = HnefataflEnv()
        obs, info = env.reset()
        self.assertEqual(int((env.board == ATTACKER).sum()), 24)
        self.assertEqual(int((env.board == DEFENDER).sum()), 12)
        self.assertEqual(env.board[5, 5], KING)
        self.assertEqual(obs["current_player"], 0)
        self.assertEqual(info["current_player_str"], "Attacker")


class MovementTests(unittest.TestCase):
    def test_only_the_king_may_land_on_restricted_squares(self):
        env = make_position(0, {(5, 5): KING, (0, 3): ATTACKER})
        self.assertFalse(env._is_valid_move(0, 3, 0, 0))
        env = make_position(1, {(0, 3): KING, (9, 9): ATTACKER})
        self.assertTrue(env._is_valid_move(0, 3, 0, 0))

    def test_pieces_may_pass_through_the_empty_throne(self):
        env = make_position(0, {(2, 2): KING, (5, 3): ATTACKER})
        self.assertFalse(env._is_valid_move(5, 3, 5, 5))
        self.assertTrue(env._is_valid_move(5, 3, 5, 7))

    def test_pieces_cannot_jump_or_move_diagonally(self):
        env = make_position(0, {(5, 5): KING, (5, 2): ATTACKER, (5, 3): DEFENDER})
        self.assertFalse(env._is_valid_move(5, 2, 5, 4))
        self.assertFalse(env._is_valid_move(5, 2, 6, 3))

    def test_invalid_move_ends_the_game_in_the_opponents_favour(self):
        env = HnefataflEnv()
        env.reset()
        # (5, 5) holds the king, which the attacker may not move.
        _, reward, terminated, _, info = env.step(encode(5, 5, 5, 6))
        self.assertTrue(terminated)
        self.assertEqual(reward, -10.0)
        self.assertEqual(info["error"], "invalid_move")
        self.assertEqual(info["is_defender_win"], 1.0)

    def test_action_mask_matches_the_move_validator(self):
        rng = np.random.default_rng(0)
        env = HnefataflEnv(rule_config=TWO_WAY)
        env.reset()
        for ply in range(40):
            mask = env.valid_action_mask()
            if ply % 8 == 0:
                expected = np.zeros(11**4, dtype=np.int8)
                for action in range(11**4):
                    r1, c1 = action // 1331, (action % 1331) // 121
                    r2, c2 = (action % 121) // 11, action % 11
                    if (r1, c1) != (r2, c2) and env._is_valid_move(r1, c1, r2, c2):
                        expected[action] = 1
                np.testing.assert_array_equal(mask, expected)
            _, _, terminated, truncated, _ = env.step(int(rng.choice(np.where(mask)[0])))
            if terminated or truncated:
                break


class CaptureTests(unittest.TestCase):
    def test_custodian_capture(self):
        env = make_position(0, {(5, 5): KING, (4, 4): DEFENDER, (4, 5): ATTACKER, (8, 3): ATTACKER})
        env.step(encode(8, 3, 4, 3))
        self.assertEqual(env.board[4, 4], EMPTY)
        self.assertEqual(env.board[4, 3], ATTACKER)

    def test_edge_capture_for_standard_piece(self):
        # Variant rule: the board edge is hostile, so one enemy captures a piece on the edge.
        env = make_position(0, {(5, 5): KING})
        env.board[0, 0] = DEFENDER
        env.board[0, 1] = ATTACKER
        env._check_captures(0, 1)
        self.assertEqual(env.board[0, 0], EMPTY, "Defender should be captured against edge")

    def test_edge_capture_is_available_in_the_opening(self):
        env = HnefataflEnv(rule_config=TWO_WAY)
        env.reset()
        env.step(encode(0, 3, 0, 2))  # a quiet attacker move
        env.step(encode(4, 4, 1, 4))  # defender steps next to the edge attacker on (0, 4)
        self.assertEqual(env.board[0, 4], EMPTY)
        self.assertEqual(int((env.board == ATTACKER).sum()), 23)

    def test_edge_capture_can_be_switched_off(self):
        rules = {"edge_is_anvil": False}
        env = HnefataflEnv(rule_config=rules)
        env.reset()
        env.step(encode(0, 3, 0, 2))
        env.step(encode(4, 4, 1, 4))
        self.assertEqual(env.board[0, 4], ATTACKER)

    def test_suicide_for_standard_piece_against_edge(self):
        # Variant rule: a piece that moves into a sandwich is removed.
        env = make_position(0, {(5, 5): KING})
        env.board[9, 0] = DEFENDER
        env.board[10, 0] = ATTACKER
        env._check_captures(10, 0)
        self.assertEqual(env.board[10, 0], EMPTY, "Attacker should suicide against edge")

    def test_moving_between_two_enemies_removes_the_mover(self):
        env = make_position(0, {(5, 5): KING, (4, 2): DEFENDER, (4, 4): DEFENDER, (8, 3): ATTACKER})
        env.step(encode(8, 3, 4, 3))
        self.assertEqual(env.board[4, 3], EMPTY)

    def test_moving_into_a_sandwich_loses_even_when_it_would_capture(self):
        env = make_position(0, {(5, 5): KING, (4, 2): DEFENDER, (4, 4): DEFENDER, (4, 5): ATTACKER, (8, 3): ATTACKER})
        env.step(encode(8, 3, 4, 3))
        self.assertEqual(env.board[4, 3], EMPTY)
        self.assertEqual(env.board[4, 4], DEFENDER)

    def test_king_does_not_capture(self):
        env = make_position(1, {(4, 2): KING, (4, 4): ATTACKER, (4, 5): DEFENDER})
        env.step(encode(4, 2, 4, 3))
        self.assertEqual(env.board[4, 4], ATTACKER)


class KingCaptureTests(unittest.TestCase):
    def test_king_edge_capture_with_three_attackers(self):
        # Default 4-way mode: the edge counts as the fourth side.
        env = make_position(0, {})
        env.board[0, 5] = KING
        env.board[1, 5] = ATTACKER
        env.board[0, 4] = ATTACKER
        env.board[0, 6] = ATTACKER
        env._check_captures(0, 6)
        self.assertEqual(env.board[0, 5], EMPTY, "King should be captured against edge")

    def test_four_way_mode_needs_all_four_sides(self):
        env = make_position(0, {(3, 3): KING, (2, 3): ATTACKER, (4, 3): ATTACKER, (3, 2): ATTACKER, (8, 4): ATTACKER, (9, 9): DEFENDER})
        _, reward, terminated, _, info = env.step(encode(8, 4, 3, 4))
        self.assertTrue(terminated)
        self.assertEqual(reward, 10.0)
        self.assertEqual(info["is_attacker_win"], 1.0)

        env = make_position(0, {(3, 3): KING, (3, 2): ATTACKER, (8, 4): ATTACKER, (9, 9): DEFENDER})
        _, _, terminated, _, _ = env.step(encode(8, 4, 3, 4))
        self.assertFalse(terminated)

    def test_two_way_mode_captures_the_king_like_a_standard_piece(self):
        env = make_position(0, {(3, 3): KING, (3, 2): ATTACKER, (8, 4): ATTACKER, (9, 9): DEFENDER}, TWO_WAY)
        _, _, terminated, _, info = env.step(encode(8, 4, 3, 4))
        self.assertTrue(terminated)
        self.assertEqual(info["is_attacker_win"], 1.0)

    def test_two_way_mode_one_attacker_captures_the_king_on_the_edge(self):
        env = make_position(0, {(0, 5): KING, (6, 5): ATTACKER, (9, 9): DEFENDER}, TWO_WAY)
        _, _, terminated, _, info = env.step(encode(6, 5, 1, 5))
        self.assertTrue(terminated)
        self.assertEqual(info["is_attacker_win"], 1.0)

    def test_two_way_mode_still_needs_four_sides_on_the_throne(self):
        env = make_position(0, {(5, 5): KING, (5, 4): ATTACKER, (8, 6): ATTACKER, (9, 9): DEFENDER}, TWO_WAY)
        _, _, terminated, _, _ = env.step(encode(8, 6, 5, 6))
        self.assertFalse(terminated)
        self.assertEqual(env.board[5, 5], KING)


class LastGuardTests(unittest.TestCase):
    """Linnaeus's rule 10: the last guard of a king held on his throne can be captured against him."""

    HELD = {(5, 5): KING, (4, 5): ATTACKER, (6, 5): ATTACKER, (5, 4): ATTACKER, (5, 6): DEFENDER, (0, 7): ATTACKER, (9, 9): DEFENDER}

    def after(self, rules, change=(), move=(0, 7, 5, 7), player=0):
        env = make_position(player, {**self.HELD, **dict(change)}, rules)
        env.step(encode(*move))
        return env

    def test_the_guard_falls(self):
        env = self.after(HISTORICAL)
        self.assertEqual((env.board[5, 6], env.board[5, 5], env.board[5, 7]), (EMPTY, KING, ATTACKER))

    def test_only_under_rules_that_have_it(self):
        self.assertEqual(self.after(dict(HISTORICAL, guard_falls_beside_king=False)).board[5, 6], DEFENDER)
        self.assertEqual(self.after(COPENHAGEN).board[5, 6], DEFENDER)

    def test_the_king_must_be_held_on_the_other_three_sides(self):
        for square in ((4, 5), (6, 5), (5, 4)):
            for piece in (EMPTY, DEFENDER):
                self.assertEqual(self.after(HISTORICAL, {square: piece}).board[5, 6], DEFENDER)

    def test_the_king_must_be_on_his_throne(self):
        """The same shape one row up: the king does not help to capture his own men elsewhere."""
        shape = {(2, 5): KING, (1, 5): ATTACKER, (3, 5): DEFENDER, (2, 4): ATTACKER, (2, 6): DEFENDER, (9, 7): ATTACKER}
        env = make_position(0, shape, HISTORICAL)
        env.step(encode(9, 7, 2, 7))
        self.assertEqual(env.board[2, 6], DEFENDER)

    def test_the_guard_may_step_in_safely(self):
        """Only an attacker's own move captures."""
        env = self.after(HISTORICAL, {(5, 6): EMPTY, (5, 7): ATTACKER, (0, 7): EMPTY, (9, 6): DEFENDER, (9, 9): EMPTY}, move=(9, 6, 5, 6), player=1)
        self.assertEqual(env.board[5, 6], DEFENDER)

    def test_then_the_king_can_be_taken(self):
        env = self.after(HISTORICAL)
        env.current_player = 0
        _, _, terminated, _, info = env.step(encode(5, 7, 5, 6))
        self.assertTrue(terminated and info["is_attacker_win"])


class GameEndTests(unittest.TestCase):
    def test_king_reaching_a_corner_wins_for_the_defender(self):
        env = make_position(1, {(0, 3): KING, (9, 9): ATTACKER})
        _, reward, terminated, _, info = env.step(encode(0, 3, 0, 0))
        self.assertTrue(terminated)
        self.assertEqual(reward, 10.0)
        self.assertEqual(info["is_defender_win"], 1.0)

    def test_step_limit_is_a_draw_with_the_legacy_reward(self):
        env = make_position(0, {(5, 5): KING, (9, 9): ATTACKER})
        env.current_step = env.max_steps - 1
        _, _, terminated, truncated, info = env.step(encode(9, 9, 9, 8))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["is_draw"], 1.0)

    def test_step_limit_is_a_defender_win_with_the_attacker_v2_reward(self):
        env = make_position(0, {(5, 5): KING, (9, 9): ATTACKER}, {"reward_mode": "attacker_v2"})
        env.current_step = env.max_steps - 1
        _, reward, terminated, _, info = env.step(encode(9, 9, 9, 8))
        self.assertTrue(terminated)
        self.assertEqual(reward, -10.0)
        self.assertEqual(info["is_defender_win"], 1.0)


if __name__ == "__main__":
    unittest.main()
