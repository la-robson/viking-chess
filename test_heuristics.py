"""
Tests for the heuristic knowledge in heuristics.py, the two-ply HeuristicAgent in
scripted.py and the potential-based reward shaping in train.py.

Run with:  python -m unittest
"""
import random
import unittest

import numpy as np

import train
from game import HnefataflEnv
from heuristics import attacker_potential, potential_for, winning_moves
from scripted import HeuristicAgent, heuristic_player, try_move

EMPTY, ATTACKER, DEFENDER, KING = 0, 1, 2, 3
TWO_WAY = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}
FOUR_WAY = {"king_capture_mode": "4_way", "edge_is_anvil": False, "corner_is_anvil": True}


def encode(r1, c1, r2, c2):
    return r1 * 11**3 + c1 * 11**2 + r2 * 11 + c2


def make_position(player, pieces, rule_config=None):
    env = HnefataflEnv(rule_config=rule_config)
    env.reset()
    env.board[:] = EMPTY
    for (r, c), piece in pieces.items():
        env.board[r, c] = piece
    env.current_player = player
    return env


def brute_force_wins(env):
    return sorted(int(a) for a in np.where(env.valid_action_mask())[0] if try_move(env, a)[0])


class WinningMoveTests(unittest.TestCase):
    def check_random_games(self, rules):
        random.seed(1)
        env = HnefataflEnv(rule_config=rules)
        positions_with_a_win = 0
        for _ in range(15):
            env.reset()
            done = False
            while not done:
                expected = brute_force_wins(env)
                self.assertEqual(winning_moves(env), expected)
                positions_with_a_win += bool(expected)
                action = random.choice(list(np.where(env.valid_action_mask())[0]))
                _, _, terminated, truncated, _ = env.step(int(action))
                done = terminated or truncated
        return positions_with_a_win

    # One test per rule set, so that they can run in parallel.
    def test_matches_trying_every_legal_move_with_two_way_capture(self):
        self.assertGreater(self.check_random_games(TWO_WAY), 20)

    def test_matches_trying_every_legal_move_with_four_way_capture(self):
        self.assertGreater(self.check_random_games(FOUR_WAY), 20)

    def test_a_piece_on_the_line_blocks_the_escape(self):
        env = make_position(1, {(0, 4): KING, (6, 6): DEFENDER, (9, 9): ATTACKER}, TWO_WAY)
        self.assertEqual(winning_moves(env), [encode(0, 4, 0, 0), encode(0, 4, 0, 10)])
        env.board[0, 7] = ATTACKER
        self.assertEqual(winning_moves(env), [encode(0, 4, 0, 0)])
        env.board[0, 2] = DEFENDER
        self.assertEqual(winning_moves(env), [])

    def test_leaves_the_position_unchanged(self):
        env = make_position(0, {(5, 8): KING, (5, 7): ATTACKER, (2, 9): ATTACKER, (3, 5): DEFENDER}, TWO_WAY)
        board = env.board.copy()
        self.assertEqual(winning_moves(env), [encode(2, 9, 5, 9)])
        np.testing.assert_array_equal(env.board, board)
        self.assertEqual(env.current_player, 0)


class PotentialTests(unittest.TestCase):
    def test_finished_games_score_the_result(self):
        self.assertEqual(attacker_potential(make_position(0, {(4, 4): ATTACKER}).board), 1.0)
        self.assertEqual(attacker_potential(make_position(0, {(0, 0): KING}).board), -1.0)

    def test_sides_are_mirror_images(self):
        env = HnefataflEnv()
        env.reset()
        self.assertEqual(potential_for(env.board, 0), -potential_for(env.board, 1))

    def test_an_open_corner_is_bad_for_the_attacker(self):
        open_line = make_position(0, {(3, 0): KING, (9, 9): ATTACKER, (6, 6): DEFENDER}).board
        blocked = open_line.copy()
        blocked[1, 0] = ATTACKER
        blocked[4, 0] = ATTACKER
        self.assertLess(attacker_potential(open_line), attacker_potential(blocked))

    def test_surrounding_the_king_is_good_for_the_attacker(self):
        loose = make_position(0, {(5, 5): KING, (2, 2): ATTACKER, (8, 8): ATTACKER}).board
        tight = make_position(0, {(5, 5): KING, (4, 5): ATTACKER, (5, 4): ATTACKER}).board
        self.assertGreater(attacker_potential(tight), attacker_potential(loose))

    def test_starting_position_is_in_range(self):
        env = HnefataflEnv()
        env.reset()
        self.assertTrue(-1.0 < attacker_potential(env.board) < 1.0)


class HeuristicAgentTests(unittest.TestCase):
    def test_takes_a_win(self):
        agent = HeuristicAgent(TWO_WAY)
        env = make_position(0, {(5, 8): KING, (5, 7): ATTACKER, (2, 9): ATTACKER, (3, 5): DEFENDER}, TWO_WAY)
        self.assertEqual(agent.predict(env._get_obs(), env.valid_action_mask())[0], encode(2, 9, 5, 9))

    def test_attacker_blocks_an_open_line_to_a_corner(self):
        # The king on (3, 0) can slide to (0, 0). The attacker must put a piece on (1, 0) or (2, 0).
        random.seed(0)
        agent = HeuristicAgent(TWO_WAY)
        env = make_position(0, {(3, 0): KING, (7, 0): ATTACKER, (2, 6): ATTACKER, (1, 8): ATTACKER, (6, 6): DEFENDER}, TWO_WAY)
        for _ in range(5):
            action, _ = agent.predict(env._get_obs(), env.valid_action_mask())
            self.assertIn(action % 121, (1 * 11 + 0, 2 * 11 + 0))
            _, _, _, _, _ = env.step(int(action))
            self.assertEqual(winning_moves(env), [])
            env = make_position(0, {(3, 0): KING, (7, 0): ATTACKER, (2, 6): ATTACKER, (1, 8): ATTACKER, (6, 6): DEFENDER}, TWO_WAY)

    def test_defender_moves_the_king_out_of_a_one_move_capture(self):
        # King on (5, 8) with an attacker on (5, 7): an attacker reaching (5, 9) captures it.
        random.seed(0)
        agent = HeuristicAgent(TWO_WAY)
        pieces = {(5, 8): KING, (5, 7): ATTACKER, (2, 9): ATTACKER, (8, 2): ATTACKER, (3, 5): DEFENDER}
        for _ in range(5):
            env = make_position(1, pieces, TWO_WAY)
            action, _ = agent.predict(env._get_obs(), env.valid_action_mask())
            env.step(int(action))
            self.assertEqual(winning_moves(env), [])

    def test_trying_moves_does_not_count_as_repeating(self):
        from rules import HISTORICAL
        env = HnefataflEnv(rule_config=HISTORICAL)
        env.reset()
        before = dict(env.positions_seen)
        for _ in range(4):  # the third try used to report a win by repetition
            self.assertEqual(try_move(env, encode(0, 3, 0, 2))[:2], (False, False))
        self.assertEqual(env.positions_seen, before)
        agent = HeuristicAgent(HISTORICAL)
        for _ in range(4):
            self.assertEqual(env.valid_action_mask()[agent.predict(env._get_obs(), env.valid_action_mask())[0]], 1)
        self.assertLessEqual(max(agent.env.positions_seen.values(), default=0), 1)

    def test_plays_a_full_game_with_legal_moves(self):
        random.seed(0)
        agent = HeuristicAgent(TWO_WAY)
        env = HnefataflEnv(rule_config=TWO_WAY)
        obs, _ = env.reset()
        for _ in range(500):
            mask = env.valid_action_mask()
            action, _ = agent.predict(obs, mask)
            self.assertEqual(mask[action], 1)
            obs, _, terminated, truncated, info = env.step(int(action))
            if terminated or truncated:
                break
        self.assertNotEqual(info.get("error"), "invalid_move")

    def test_rating_update_survives_a_pruned_opponent(self):
        # A game can end after its opponent has been pruned from the pool.
        pool = train.OpponentPool(TWO_WAY, {"random": 0.5})
        pool.add_opponent("latest_attacker", None)
        for i in (10, 20, 30):
            pool.add_opponent(f"defender_iter_{i}", None)
        pool.prune_historical("defender", 2)
        self.assertNotIn("defender_iter_10", pool.pool)
        self.assertEqual(pool.get_elo("defender_iter_10"), 1000.0)
        pool.update_elo("latest_attacker", "defender_iter_10", 1.0)
        self.assertGreater(pool.get_elo("latest_attacker"), 1000.0)

    def test_is_available_as_a_fixed_opponent(self):
        pool = train.OpponentPool(TWO_WAY, {"heuristic": 0.3, "heuristic_soft": 0.2})
        self.assertIsInstance(pool.pool["heuristic"]["model"], type(heuristic_player(TWO_WAY)))
        self.assertEqual(pool.pool["heuristic"]["model"].epsilon, 0.0)
        self.assertEqual(pool.pool["heuristic_soft"]["model"].epsilon, 0.25)


class DestinationHeadTests(unittest.TestCase):
    def test_destination_index_points_at_the_landing_square(self):
        index = train.build_destination_index()
        # (0, 3) -> (2, 3): direction 2 (down), distance 2, read at (2, 3).
        self.assertEqual(int(index[encode(0, 3, 2, 3)]), (2 * 10 + 1) * 121 + 2 * 11 + 3)
        # (4, 9) -> (4, 1): direction 1 (left), distance 8, read at (4, 1).
        self.assertEqual(int(index[encode(4, 9, 4, 1)]), (1 * 10 + 7) * 121 + 4 * 11 + 1)

    def test_option_survives_saving_and_loading(self):
        import tempfile, os
        config = {"network_architecture": "spatial",
                  "policy_kwargs": {"destination_head": True, "features_extractor_kwargs": {"channels": 8, "blocks": 1}}}
        model = train.HybridMaskablePPO(train.policy_class_for(config), HnefataflEnv(), n_steps=16, batch_size=16,
                                        device="cpu", policy_kwargs=train.build_policy_kwargs(config))
        self.assertTrue(model.policy.action_net.use_destination)
        env = HnefataflEnv()
        obs, _ = env.reset()
        action, _ = model.predict(obs, action_masks=env.valid_action_mask())
        self.assertEqual(env.valid_action_mask()[action], 1)
        with tempfile.TemporaryDirectory() as folder:
            model.save(os.path.join(folder, "model"))
            loaded = train.MaskablePPO.load(os.path.join(folder, "model"), device="cpu")
        self.assertTrue(loaded.policy.action_net.use_destination)


class FineTuneTests(unittest.TestCase):
    """The KL anchor, critic warm-up and policy ramp in HybridMaskablePPO."""

    def make_model(self):
        import torch
        from stable_baselines3.common.vec_env import DummyVecEnv
        torch.manual_seed(0)
        np.random.seed(0)
        random.seed(0)
        pool = train.OpponentPool(TWO_WAY, {"random": 1.0})
        pool.add_opponent("latest_attacker", None)
        env = DummyVecEnv([train.make_env(0, "latest_attacker", pool, "defender", False, TWO_WAY)])
        config = {"network_architecture": "spatial",
                  "policy_kwargs": {"destination_head": True, "features_extractor_kwargs": {"channels": 8, "blocks": 1}}}
        return train.HybridMaskablePPO(train.policy_class_for(config), env, n_steps=32, batch_size=16, n_epochs=2,
                                       learning_rate=1e-3, device="cpu", policy_kwargs=train.build_policy_kwargs(config))

    def parameters(self, module):
        return [p.detach().clone() for p in module.parameters()]

    def test_schedule(self):
        model = self.make_model()
        model.set_anchor(kl_start=1.0, kl_end=0.1, kl_decay_updates=10, critic_warmup_updates=2, policy_ramp_updates=4)
        expected = [(1.0, 0.0, True), (0.91, 0.0, True), (0.82, 0.25, False), (0.73, 0.5, False),
                    (0.64, 0.75, False), (0.55, 1.0, False), (0.46, 1.0, False)]
        for beta, weight, warm in expected:
            got = model.schedule()
            self.assertAlmostEqual(got[0], beta)
            self.assertAlmostEqual(got[1], weight)
            self.assertEqual(got[2], warm)
            model.anchor_updates += 1
        model.anchor_updates = 50
        self.assertAlmostEqual(model.schedule()[0], 0.1)

    def test_critic_warmup_moves_only_the_value_head(self):
        model = self.make_model()
        model.set_anchor(critic_warmup_updates=5)
        policy_before = self.parameters(model.policy.features_extractor) + self.parameters(model.policy.action_net)
        value_before = self.parameters(model.policy.value_net)
        model.learn(32)
        policy_after = self.parameters(model.policy.features_extractor) + self.parameters(model.policy.action_net)
        value_after = self.parameters(model.policy.value_net)
        self.assertTrue(all(np.allclose(a.numpy(), b.numpy()) for a, b in zip(policy_before, policy_after)))
        self.assertFalse(all(np.allclose(a.numpy(), b.numpy()) for a, b in zip(value_before, value_after)))
        self.assertEqual(model.anchor_updates, 1)

    def test_kl_to_the_anchor_starts_at_zero_and_grows_as_the_policy_moves(self):
        import torch
        model = self.make_model()
        model.set_anchor(kl_start=0.5, kl_end=0.5, kl_decay_updates=1)
        env = HnefataflEnv(rule_config=TWO_WAY)
        obs, _ = env.reset()
        mask = env.valid_action_mask()
        batch = {k: torch.as_tensor(np.asarray(v)[None]) for k, v in obs.items()}
        batch, _ = model.policy.obs_to_tensor(obs)
        masks = torch.as_tensor(mask[None]).bool()
        actions = torch.zeros(1, dtype=torch.long)

        def kl():
            logits = model._evaluate(model.policy, batch, actions, masks)[3]
            anchor = model._evaluate(model.anchor_policy, batch, actions, masks)[3]
            p = torch.softmax(anchor, 1)
            terms = p * (torch.log_softmax(anchor, 1) - torch.log_softmax(logits, 1))
            return torch.where(masks, terms, torch.zeros_like(terms)).sum().item()

        self.assertAlmostEqual(kl(), 0.0, places=6)
        model.learn(64)
        self.assertGreater(kl(), 0.0)
        self.assertEqual(model.anchor_updates, 2)

    def test_saving_skips_the_anchor(self):
        import tempfile, os
        model = self.make_model()
        model.set_anchor(critic_warmup_updates=1)
        model.learn(32)
        with tempfile.TemporaryDirectory() as folder:
            model.save(os.path.join(folder, "model"))
            loaded = train.HybridMaskablePPO.load(os.path.join(folder, "model"), device="cpu")
        self.assertIsNone(loaded.anchor_policy)
        self.assertIsNone(loaded.anchor_settings)


class ShapingTests(unittest.TestCase):
    def play_one_game(self, playing_as, weight, gamma, seed=0):
        np.random.seed(seed)
        random.seed(seed)
        rules = dict(TWO_WAY, reward_mode="sparse")
        pool = train.OpponentPool(rules, {"random": 1.0})
        pool.add_opponent("latest_attacker", None)
        pool.add_opponent("latest_defender", None)
        name, prefix = ("latest_attacker", "defender") if playing_as == 0 else ("latest_defender", "attacker")
        shaping = {"weight": weight, "gamma": gamma} if weight else None
        env = train.OpponentWrapper(HnefataflEnv(rule_config=rules), playing_as, name, pool, prefix,
                                    use_elo_ranking=False, shaping=shaping)
        env.reset(seed=seed)
        start_phi = env._phi
        rewards = []
        for _ in range(600):
            mask = env.unwrapped.valid_action_mask()
            _, reward, terminated, truncated, info = env.step(int(np.random.choice(np.where(mask)[0])))
            rewards.append(reward)
            if terminated or truncated:
                break
        return rewards, start_phi, terminated

    def test_shaping_terms_telescope_over_a_game(self):
        # With gamma = 1 the shaping terms add up to -Phi(start), whatever happens in between.
        for side in (0, 1):
            for seed in range(3):
                plain, _, terminated = self.play_one_game(side, 0, 1.0, seed)
                shaped, start_phi, _ = self.play_one_game(side, 2.0, 1.0, seed)
                self.assertEqual(len(plain), len(shaped))
                if terminated:
                    self.assertAlmostEqual(sum(shaped) - sum(plain), -2.0 * start_phi, places=6)

    def test_sparse_reward_mode_has_no_shaping(self):
        env = HnefataflEnv(rule_config=dict(TWO_WAY, reward_mode="sparse"))
        env.reset()
        _, reward, _, _, _ = env.step(encode(0, 3, 2, 3))
        self.assertAlmostEqual(reward, -0.01)


if __name__ == "__main__":
    unittest.main()
