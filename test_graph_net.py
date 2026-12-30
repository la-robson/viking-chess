"""
Tests for the graph network: its edges, its symmetry and its place in the policy.

Run with:  python -m unittest
"""
import os
import random
import tempfile
import unittest

import numpy as np
import torch

import train
from game import HnefataflEnv
from graph_net import HnefataflGraph, ray_table, symmetries


def model_for(symmetric):
    config = {"network_architecture": "graph", "policy_kwargs": {
        "graph_heads": True, "features_extractor_kwargs": {"channels": 16, "blocks": 2, "symmetric": symmetric}}}
    torch.manual_seed(0)
    model = train.HybridMaskablePPO(train.policy_class_for(config), HnefataflEnv(), n_steps=16, batch_size=16,
                                    device="cpu", policy_kwargs=train.build_policy_kwargs(config))
    # The layers start as the identity; give them real weights so the tests test something.
    for layer in model.policy.features_extractor.layers:
        torch.nn.init.normal_(layer.out.weight, std=0.2)
    return model


def positions(count=6):
    random.seed(0)
    env, out = HnefataflEnv(), []
    env.reset()
    for ply in range(40 * count):
        if ply % 40 == 20:
            out.append((env.board.copy(), env.current_player))
        action = random.choice(list(np.flatnonzero(env.valid_action_mask())))
        if any(env.step(int(action))[2:4]):
            env.reset()
    return out


def outputs(model, boards, players):
    obs = {"board": torch.as_tensor(np.stack(boards)), "current_player": torch.as_tensor(players)}
    with torch.no_grad():
        features = model.policy.extract_features(obs)
        return model.policy.action_net(features).numpy(), model.policy.value_net(features).numpy()


class GraphNetTests(unittest.TestCase):
    def test_symmetries_are_the_eight_of_the_square_and_keep_lines(self):
        perms = symmetries()
        self.assertEqual(len({tuple(p) for p in perms}), 8)
        for p in perms:
            self.assertEqual(p[60], 60)
            self.assertEqual({p[s] for s in (0, 10, 110, 120)}, {0, 10, 110, 120})
            r, c = np.divmod(p.reshape(11, 11), 11)
            self.assertTrue((np.abs(np.diff(r, axis=1)) + np.abs(np.diff(c, axis=1)) == 1).all())

    def test_messages_equal_walking_every_line(self):
        """The running-total shortcut against a plain walk along each line."""
        net = HnefataflGraph(HnefataflEnv().observation_space, channels=8, blocks=1)
        captured = {}
        net.layers[0].forward = lambda h, gather, king, seen, rules: captured.update(h=h, m=gather(h)) or h
        boards, players = zip(*positions(4))
        boards = boards + (np.zeros((11, 11), dtype=np.int8),)  # an empty board: lines that cross all of it
        with torch.no_grad():
            net({"board": torch.as_tensor(np.stack(boards)), "current_player": torch.eye(2)[list(players) + [0]]})
        h, m = captured["h"].numpy(), captured["m"].numpy()
        rays, kinds = ray_table(), 0
        for b, board in enumerate(boards):
            flat = np.append(board.reshape(-1), 9)  # 9: off the board
            for d in range(4):
                for s in range(121):
                    line = list(rays[d, s]) + [121]
                    k = next(i for i, q in enumerate(line) if flat[q] != 0)
                    zero = np.zeros(8)
                    step = h[b, line[0]] if line[0] < 121 else zero
                    sight = h[b, line[k]] if line[k] < 121 else zero
                    slide = h[b, line[:k]].mean(axis=0) if k else zero
                    kinds |= (1 if k else 2) | (4 if line[k] < 121 else 8)
                    np.testing.assert_allclose(m[b, d, s], np.concatenate([step, sight, sight / (k + 1), slide]), atol=1e-5)
        self.assertEqual(kinds, 15)  # with and without empty squares, ending on a piece and at the edge

    def test_symmetric_network_turns_with_the_board(self):
        model, asymmetric = model_for(True), model_for(False)
        boards, players = zip(*positions())
        logits, values = outputs(model, boards, players)
        self.assertGreater(logits[:, model.policy.action_net.slides.numpy()].std(), 1e-3)
        differs = 0.0
        for perm in symmetries():
            turned = np.stack([b.reshape(-1)[np.argsort(perm)].reshape(11, 11) for b in boards])
            actions = (perm[:, None] * 121 + perm[None]).reshape(-1)
            new_logits, new_values = outputs(model, turned, players)
            np.testing.assert_allclose(new_logits[:, actions], logits, atol=1e-4)
            np.testing.assert_allclose(new_values, values, atol=1e-4)
            differs = max(differs, np.abs(outputs(asymmetric, turned, players)[1] - outputs(asymmetric, boards, players)[1]).max())
        self.assertGreater(differs, 1e-3)  # the check can fail: the directional network does not have this property

    def test_extras_keep_the_symmetry(self):
        from networks import build_network
        boards, players = zip(*positions(4))
        boards, players = np.stack(boards).reshape(-1, 121), torch.as_tensor(players)
        from fast_engine import Rules
        from rules import COPENHAGEN, HISTORICAL
        sets = [Rules.from_config(r).vector() for r in (HISTORICAL, COPENHAGEN)]
        rules = torch.as_tensor(np.stack([sets[i % 2] for i in range(len(boards))]))
        for extra in ({"context": True}, {"pattern": "GAG"}, {"context": True, "pattern": "AG"}, {"context": True, "rule_inputs": 16}):
            torch.manual_seed(1)
            net = build_network({"type": "graph", "channels": 16, "blocks": 2, "symmetric": True, **extra})
            for name, p in net.named_parameters():  # wake up the parts that start at zero
                if p.abs().sum() == 0:
                    torch.nn.init.normal_(p, std=0.2)
            with torch.no_grad():
                logits, values = net(torch.as_tensor(boards), players, rules)
                for perm in symmetries()[1:]:
                    turned = np.empty_like(boards)
                    turned[:, perm] = boards
                    actions = (perm[:, None] * 121 + perm[None]).reshape(-1)
                    again, value = net(torch.as_tensor(turned), players, rules)
                    np.testing.assert_allclose(again[:, actions].numpy(), logits.numpy(), atol=2e-4)
                    np.testing.assert_allclose(value.numpy(), values.numpy(), atol=2e-4)
                other, _ = net(torch.as_tensor(boards), players, rules.flip(0))
                legal = net.policy.slides
                self.assertEqual("rule_inputs" in extra, bool((other - logits)[:, legal].abs().max() > 1e-3))

    def test_plays_legal_moves_and_reloads(self):
        model, env = model_for(True), HnefataflEnv()
        obs, _ = env.reset()
        mask = env.valid_action_mask()
        self.assertEqual(mask[model.predict(obs, action_masks=mask, deterministic=True)[0]], 1)
        with tempfile.TemporaryDirectory() as folder:
            model.save(os.path.join(folder, "m"))
            loaded = train.MaskablePPO.load(os.path.join(folder, "m"), device="cpu")
        boards, players = zip(*positions(2))
        np.testing.assert_array_equal(outputs(model, boards, players)[0], outputs(loaded, boards, players)[0])


if __name__ == "__main__":
    unittest.main()
