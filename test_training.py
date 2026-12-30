"""
Tests for the improved training setup: the scripted player, fixed opponents in
the pool, and the "spatial" network.

Run with:  python -m unittest
"""
import random
import unittest

import numpy as np
import torch
import yaml

import train
from stable_baselines3.common.preprocessing import preprocess_obs
from game import HnefataflEnv
from mcts import evaluate_state
from scripted import ScriptedAgent, one_move_wins, try_move

EMPTY, ATTACKER, DEFENDER, KING = 0, 1, 2, 3
TWO_WAY = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}
SPATIAL = {"network_architecture": "spatial", "policy_kwargs": {"features_extractor_kwargs": {"channels": 16, "blocks": 2}}}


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


# Attacker to move: (2, 9) -> (5, 9) captures the king on (5, 8) against the attacker on (5, 7).
KING_CAPTURE = {(5, 8): KING, (5, 7): ATTACKER, (2, 9): ATTACKER, (8, 2): ATTACKER, (3, 5): DEFENDER, (8, 8): DEFENDER}


class ScriptedAgentTests(unittest.TestCase):
    def test_try_move_leaves_the_position_unchanged(self):
        env = make_position(0, KING_CAPTURE, TWO_WAY)
        board = env.board.copy()
        wins, loses, captured, lost = try_move(env, encode(2, 9, 5, 9))
        self.assertTrue(wins)
        self.assertFalse(loses)
        np.testing.assert_array_equal(env.board, board)
        self.assertEqual((env.current_player, env.current_step), (0, 0))

    def test_one_move_wins_lists_exactly_the_winning_moves(self):
        env = make_position(0, KING_CAPTURE, TWO_WAY)
        self.assertEqual(one_move_wins(env), [encode(2, 9, 5, 9)])
        self.assertEqual(one_move_wins(make_position(1, KING_CAPTURE, TWO_WAY)), [])

    def test_takes_a_winning_move_for_either_side(self):
        agent = ScriptedAgent(TWO_WAY)
        env = make_position(0, KING_CAPTURE, TWO_WAY)
        action, _ = agent.predict(env._get_obs(), action_masks=env.valid_action_mask())
        self.assertEqual(action, encode(2, 9, 5, 9))

        # The king on (3, 0) can reach the corner (0, 0); an attacker on (7, 0) closes the other one.
        env = make_position(1, {(3, 0): KING, (6, 6): DEFENDER, (7, 0): ATTACKER, (9, 4): ATTACKER}, TWO_WAY)
        action, _ = agent.predict(env._get_obs())  # works without a mask too
        self.assertEqual(action, encode(3, 0, 0, 0))

    def test_captures_when_it_cannot_win(self):
        random.seed(0)
        agent = ScriptedAgent(TWO_WAY)
        env = make_position(0, {(5, 5): KING, (4, 4): DEFENDER, (4, 5): ATTACKER, (8, 3): ATTACKER, (9, 9): ATTACKER}, TWO_WAY)
        for _ in range(5):
            action, _ = agent.predict(env._get_obs(), action_masks=env.valid_action_mask())
            self.assertEqual(action, encode(8, 3, 4, 3))

    def test_does_not_walk_the_king_into_the_one_square_that_loses(self):
        # The king on (3, 3) may step to (3, 4), between attackers on (2, 4) and (4, 4)... that square
        # is a sandwich on the column, so the move loses at once. The script must avoid it.
        random.seed(0)
        agent = ScriptedAgent(TWO_WAY)
        pieces = {(3, 3): KING, (2, 4): ATTACKER, (4, 4): ATTACKER, (9, 9): ATTACKER}
        env = make_position(1, pieces, TWO_WAY)
        losing = [a for a in np.where(env.valid_action_mask())[0] if try_move(env, a)[1]]
        for _ in range(30):
            action, _ = agent.predict(env._get_obs(), action_masks=env.valid_action_mask())
            self.assertNotIn(action, losing)

    def test_epsilon_one_plays_any_legal_move(self):
        random.seed(0)
        agent = ScriptedAgent(TWO_WAY, epsilon=1.0)
        env = make_position(0, KING_CAPTURE, TWO_WAY)
        mask = env.valid_action_mask()
        actions = {agent.predict(env._get_obs(), action_masks=mask)[0] for _ in range(60)}
        self.assertGreater(len(actions), 10)
        self.assertTrue(all(mask[a] == 1 for a in actions))


class FixedOpponentTests(unittest.TestCase):
    def make_pool(self, fixed):
        pool = train.OpponentPool(TWO_WAY, fixed)
        pool.add_opponent("latest_attacker", None)
        pool.add_opponent("latest_defender", None)
        pool.add_opponent("defender_iter_5", None)
        return pool

    def test_fixed_opponents_are_met_with_their_probability(self):
        np.random.seed(0)
        pool = self.make_pool({"random": 0.1, "scripted_soft": 0.2, "scripted": 0.2})
        draws = [pool.sample_opponent(1000.0, "defender", False)[0] for _ in range(4000)]
        share = {name: draws.count(name) / len(draws) for name in set(draws)}
        self.assertEqual(set(share), {"random", "scripted_soft", "scripted", "latest_defender", "defender_iter_5"})
        self.assertAlmostEqual(share["random"], 0.1, delta=0.03)
        self.assertAlmostEqual(share["scripted_soft"], 0.2, delta=0.03)
        self.assertAlmostEqual(share["scripted"], 0.2, delta=0.03)
        self.assertAlmostEqual(share["latest_defender"] + share["defender_iter_5"], 0.5, delta=0.04)

    def test_scripted_opponents_are_scripted_agents(self):
        pool = self.make_pool({"scripted_soft": 0.2, "scripted": 0.2})
        self.assertIsInstance(pool.pool["scripted"]["model"], ScriptedAgent)
        self.assertEqual(pool.pool["scripted"]["model"].epsilon, 0.0)
        self.assertEqual(pool.pool["scripted_soft"]["model"].epsilon, 0.5)

    def test_fixed_opponent_ratings_do_not_move(self):
        pool = self.make_pool({"scripted": 0.5})
        pool.update_elo("latest_attacker", "scripted", 1.0)
        self.assertEqual(pool.get_elo("scripted"), 1000.0)
        self.assertGreater(pool.get_elo("latest_attacker"), 1000.0)

    def test_without_fixed_opponents_random_is_one_of_the_names(self):
        np.random.seed(0)
        pool = self.make_pool(None)
        draws = {pool.sample_opponent(1000.0, "defender", False)[0] for _ in range(300)}
        self.assertEqual(draws, {"random", "latest_defender", "defender_iter_5"})

    def test_bad_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            train.OpponentPool(TWO_WAY, {"grandmaster": 0.5})
        with self.assertRaises(ValueError):
            train.OpponentPool(TWO_WAY, {"random": 0.6, "scripted": 0.6})

    def test_a_game_against_the_scripted_opponent_runs_to_the_end(self):
        np.random.seed(0)
        random.seed(0)
        rng = np.random.default_rng(0)
        pool = train.OpponentPool(TWO_WAY, {"scripted": 1.0})
        pool.add_opponent("latest_attacker", None)
        env = train.OpponentWrapper(HnefataflEnv(rule_config=TWO_WAY), 0, "latest_attacker", pool, "defender", use_elo_ranking=False)
        obs, _ = env.reset()
        self.assertEqual(env.current_opponent_name, "scripted")
        for _ in range(600):
            mask = env.unwrapped.valid_action_mask()
            obs, _, terminated, truncated, info = env.step(int(rng.choice(np.where(mask)[0])))
            if terminated or truncated:
                break
        self.assertTrue(terminated or truncated)


class SpatialNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = train.HybridMaskablePPO(
            train.policy_class_for(SPATIAL), HnefataflEnv(), n_steps=16, batch_size=16, n_epochs=1, device="cpu",
            policy_kwargs=train.build_policy_kwargs(SPATIAL), seed=0,
        )

    def test_config_selects_the_spatial_policy(self):
        self.assertIs(train.policy_class_for(SPATIAL), train.SpatialPolicy)
        self.assertEqual(train.policy_class_for({"network_architecture": "resnet"}), "MultiInputPolicy")
        kwargs = train.build_policy_kwargs(SPATIAL)
        self.assertIs(kwargs["features_extractor_class"], train.HnefataflPlanes)
        self.assertEqual(kwargs["net_arch"], {"pi": [], "vf": []})

    def test_league_config_is_plain_yaml_and_selects_the_spatial_policy(self):
        with open("config_league.yaml", "r") as f:
            config = yaml.safe_load(f)
        before = yaml.safe_dump(config)
        self.assertIs(train.policy_class_for(config), train.SpatialPolicy)
        train.build_policy_kwargs(config)
        self.assertEqual(yaml.safe_dump(config), before)
        train.OpponentPool(config["rule_config"], config["fixed_opponents"])

    def test_move_index_covers_every_slide_exactly_once(self):
        index, valid = train.build_move_index()
        self.assertEqual(int(valid.sum()), 121 * 20)             # 10 squares along the row + 10 along the column
        self.assertEqual(len(set(index[valid].tolist())), 121 * 20)
        self.assertLess(int(index.max()), 40 * 121)
        # (3, 4) -> (3, 7): direction 0 (right), distance 3 -> plane 2, read at square (3, 4)
        self.assertEqual(int(index[encode(3, 4, 3, 7)]), 2 * 121 + 3 * 11 + 4)
        self.assertFalse(bool(valid[encode(3, 4, 5, 7)]))
        self.assertFalse(bool(valid[encode(3, 4, 3, 4)]))
        env = HnefataflEnv()
        env.reset()
        self.assertTrue(bool(valid.numpy()[env.valid_action_mask() == 1].all()))

    def test_board_planes(self):
        env = HnefataflEnv()
        obs, _ = env.reset()
        policy = self.model.policy
        obs_tensor, _ = policy.obs_to_tensor(obs)
        planes = policy.features_extractor.planes(preprocess_obs(obs_tensor, policy.observation_space))[0]
        self.assertEqual(tuple(planes.shape), (8, 11, 11))
        self.assertEqual([int(planes[i].sum()) for i in range(3)], [24, 12, 1])   # attackers, defenders, king
        self.assertEqual(float(planes[2, 5, 5]), 1.0)
        self.assertEqual((float(planes[3].min()), float(planes[4].max())), (1.0, 0.0))   # attacker to move
        self.assertEqual((int(planes[5].sum()), int(planes[6].sum()), int(planes[7].sum())), (4, 1, 121))

    def test_policy_is_near_uniform_over_legal_moves_at_the_start(self):
        env = HnefataflEnv()
        obs, _ = env.reset()
        mask = env.valid_action_mask()
        probs, value = evaluate_state(self.model, obs, mask)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
        self.assertEqual(float(probs[mask == 0].sum()), 0.0)
        legal = probs[mask == 1]
        self.assertLess(float(legal.max() / legal.min()), 2.0)

    def test_optimiser_covers_the_spatial_heads(self):
        policy = self.model.policy
        in_optimiser = {id(p) for group in policy.optimizer.param_groups for p in group["params"]}
        for name, parameter in policy.named_parameters():
            self.assertIn(id(parameter), in_optimiser, name)
        self.assertIsInstance(policy.action_net, train.SpatialActionHead)
        self.assertIsInstance(policy.value_net, train.SpatialValueHead)

    def run_one_update(self, train_device):
        env = train.ActionMasker(HnefataflEnv(), train.mask_fn)
        model = train.HybridMaskablePPO(
            train.policy_class_for(SPATIAL), env, n_steps=32, batch_size=16, n_epochs=1, device="cpu",
            policy_kwargs=train.build_policy_kwargs(SPATIAL), seed=0,
        )
        model.train_device = train_device
        before = [p.detach().clone() for p in model.policy.parameters()]
        model.learn(total_timesteps=32)
        after = list(model.policy.parameters())
        self.assertTrue(all(p.device.type == "cpu" for p in after))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(after, before)))
        self.assertTrue(all(torch.isfinite(p).all() for p in after))
        self.assertEqual(model.rollout_buffer.device.type, "cpu")
        return model

    def test_update_on_the_cpu(self):
        self.run_one_update(None)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs an Apple GPU")
    def test_update_on_the_gpu_returns_the_policy_to_the_cpu(self):
        model = self.run_one_update("mps")
        for state in model.policy.optimizer.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    self.assertEqual(value.device.type, "cpu")
        # A second update must work too: the optimiser state has to travel with the policy.
        model.learn(total_timesteps=32)


if __name__ == "__main__":
    unittest.main()
