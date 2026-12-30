"""
Tests for the training and evaluation plumbing that can be checked without a
training run: config handling, the opponent pool and wrapper, and match play.

Run with:  python -m unittest
"""
import unittest

import numpy as np
import yaml

import train
from eval_elo import RandomAgent, calculate_elo, play_match
from game import HnefataflEnv


class PolicyKwargsTests(unittest.TestCase):
    def load_config(self):
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)

    def test_config_stays_plain_yaml(self):
        # train.py saves the config next to each run; it must reload with safe_load.
        config = self.load_config()
        before = yaml.safe_dump(config)
        train.build_policy_kwargs(config)
        self.assertEqual(yaml.safe_dump(config), before)
        self.assertEqual(yaml.safe_load(yaml.safe_dump(config)), config)

    def test_adds_extractor_optimiser_and_activation(self):
        kwargs = train.build_policy_kwargs(self.load_config())
        self.assertIs(kwargs["features_extractor_class"], train.HnefataflResNet)
        self.assertIs(kwargs["optimizer_class"], train.torch.optim.AdamW)
        self.assertIs(kwargs["activation_fn"], train.nn.ReLU)
        self.assertEqual(kwargs["net_arch"], {"pi": [128, 128, 128], "vf": [128, 128, 128]})

    def test_architecture_names(self):
        for name, cls in (("mlp", train.HnefataflMLP), ("cnn", train.HnefataflCNN), ("resnet", train.HnefataflResNet)):
            kwargs = train.build_policy_kwargs({"network_architecture": name})
            self.assertIs(kwargs["features_extractor_class"], cls)
        self.assertNotIn("optimizer_class", train.build_policy_kwargs({"use_adamw": False}))


class OpponentPoolTests(unittest.TestCase):
    def test_random_opponent_rating_is_fixed(self):
        pool = train.OpponentPool()
        pool.add_opponent("latest_attacker", None, 1000.0)
        pool.update_elo("latest_attacker", "random", 1.0)
        self.assertEqual(pool.get_elo("random"), 1000.0)
        self.assertGreater(pool.get_elo("latest_attacker"), 1000.0)

    def test_prune_keeps_the_most_recent_checkpoints(self):
        pool = train.OpponentPool()
        pool.add_opponent("latest_defender", None)
        for i in (5, 10, 15, 20):
            pool.add_opponent(f"defender_iter_{i}", None)
            pool.add_opponent(f"attacker_iter_{i}", None)
        pool.prune_historical("defender", 2)
        names = set(pool.pool)
        self.assertEqual({n for n in names if n.startswith("defender_iter_")}, {"defender_iter_15", "defender_iter_20"})
        self.assertEqual(len([n for n in names if n.startswith("attacker_iter_")]), 4)
        self.assertIn("random", names)
        self.assertIn("latest_defender", names)

    def test_sampling_only_offers_the_other_side(self):
        pool = train.OpponentPool()
        pool.add_opponent("latest_attacker", None)
        pool.add_opponent("latest_defender", None)
        pool.add_opponent("attacker_iter_5", None)
        pool.add_opponent("defender_iter_5", None)
        for use_elo in (False, True):
            seen = {pool.sample_opponent(1000.0, "defender", use_elo)[0] for _ in range(200)}
            self.assertEqual(seen, {"random", "latest_defender", "defender_iter_5"})


class OpponentWrapperTests(unittest.TestCase):
    def make_env(self, playing_as):
        pool = train.OpponentPool()
        pool.add_opponent("latest_attacker", None)
        pool.add_opponent("latest_defender", None)
        agent = "latest_attacker" if playing_as == 0 else "latest_defender"
        prefix = "defender" if playing_as == 0 else "attacker"
        return train.OpponentWrapper(HnefataflEnv(), playing_as, agent, pool, prefix, use_elo_ranking=True), pool, agent

    def test_learner_always_gets_its_own_turn(self):
        np.random.seed(0)
        rng = np.random.default_rng(0)
        for playing_as in (0, 1):
            env, pool, agent = self.make_env(playing_as)
            obs, _ = env.reset()
            self.assertEqual(obs["current_player"], playing_as)
            for _ in range(600):
                mask = env.unwrapped.valid_action_mask()
                obs, reward, terminated, truncated, info = env.step(int(rng.choice(np.where(mask)[0])))
                if terminated or truncated:
                    break
                self.assertEqual(obs["current_player"], playing_as)
            self.assertTrue(terminated or truncated)
            # The finished game was scored against the opponent it was played with.
            self.assertIn("agent_elo", info)
            self.assertEqual(info["agent_elo"], pool.get_elo(agent))


class RecordingAgent(RandomAgent):
    """A random player that remembers how it was asked to choose its moves."""
    def __init__(self):
        self.flags = set()

    def predict(self, obs, action_masks=None, deterministic=False):
        self.flags.add(deterministic)
        return super().predict(obs, action_masks=action_masks, deterministic=deterministic)


class MatchPlayTests(unittest.TestCase):
    def test_play_match_samples_by_default_and_can_be_greedy(self):
        env = HnefataflEnv()
        attacker, defender = RecordingAgent(), RecordingAgent()
        self.assertIn(play_match(env, attacker, defender), (0.0, 0.5, 1.0))
        self.assertEqual(attacker.flags | defender.flags, {False})

        attacker, defender = RecordingAgent(), RecordingAgent()
        play_match(env, attacker, defender, deterministic=True)
        self.assertEqual(attacker.flags | defender.flags, {True})

    def test_elo_update_is_zero_sum(self):
        a, b = calculate_elo(1000.0, 1200.0, 1.0)
        self.assertAlmostEqual((a - 1000.0) + (b - 1200.0), 0.0)
        self.assertGreater(a, 1000.0)


if __name__ == "__main__":
    unittest.main()
