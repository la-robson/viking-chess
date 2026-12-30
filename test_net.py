"""
Checks the C version of the graph network (net.c) against PyTorch.

Run with:  python -m unittest
"""
import random
import unittest

import numpy as np
import torch

from fast_engine import Engine, Rules
from fast_net import FastNet
from game import HnefataflEnv
from graph_net import RULE_INPUTS
from grow import grow, grow_optimiser
from networks import add_rule_inputs, build_network
from rules import RULE_SETS
from selfplay import start_board
from tree_search import Forest, legal_lists, rule_vectors, rules_array

PHONE = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": "king", "corner_is_anvil": True,
         "throne_is_passable": False, "king_is_armed": True, "sandwich_is_fatal": False,
         "king_beside_throne_needs_all_sides": True}


def positions(count):
    random.seed(0)
    engine, out = Engine(PHONE), []
    while len(out) < count:
        board, player = start_board(PHONE), 0
        for ply in range(random.randrange(150)):
            if engine.play(board, player, random.choice(engine.legal(board, player).tolist())):
                board, player = start_board(PHONE), 1
            player = 1 - player
        out.append((board, player))
    return np.stack([b for b, _ in out]), np.array([p for _, p in out], np.int8)


def network(**extra):
    torch.manual_seed(0)
    net = build_network({"type": "graph", "channels": 32, "blocks": 3, "symmetric": True, **extra}).eval()
    for p in net.parameters():  # wake up the parts that start at zero, and use every bias
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.3)
    return net


class FastNetTests(unittest.TestCase):
    def test_same_answers_as_pytorch(self):
        boards, players = positions(70)
        sets = [Rules.from_config(r) for r in RULE_SETS.values()]
        mixed = rules_array([sets[i % len(sets)] for i in range(len(boards))])
        legal, count = legal_lists(boards, players, mixed)
        vectors = np.stack([sets[i % len(sets)].vector() for i in range(len(boards))])
        np.testing.assert_array_equal(vectors, rule_vectors(mixed))
        vectors = torch.as_tensor(vectors)
        for extra in ({}, {"context": True}, {"channels": 48, "blocks": 1}, {"context": True, "rule_inputs": 16},
                      {"context": True, "rule_inputs": 16, "channels": 48, "grown_from": 32}):
            net = network(**extra)
            with torch.no_grad():
                full, value = net(torch.as_tensor(boards), torch.as_tensor(players), vectors)
            for chunk in (1, 8, 64):
                logits, values = FastNet(net)(boards, players, legal, count, mixed, chunk=chunk)
                np.testing.assert_allclose(values, value.numpy(), atol=2e-4)
                for i in range(len(boards)):
                    k = count[i]
                    np.testing.assert_allclose(logits[i, :k], full[i, legal[i, :k]].numpy(), atol=2e-3, rtol=1e-3)
            self.assertGreater(value.std().item(), 1e-3)

    def test_a_grown_network_plays_the_same_and_can_learn(self):
        old = network(context=True, rule_inputs=16)
        boards, players = positions(20)
        rules = torch.as_tensor(np.stack([Rules.from_config(RULE_SETS["copenhagen"]).vector()] * 20))
        ask = lambda net: net(torch.as_tensor(boards), torch.as_tensor(players), rules)
        optimiser = torch.optim.AdamW(old.parameters(), lr=1e-3)
        logits, value = ask(old)
        (logits.logsumexp(dim=1).sum() + value.sum()).backward()
        optimiser.step()
        torch.manual_seed(1)
        wide = build_network({"type": "graph", "channels": 48, "blocks": 3, "symmetric": True, "context": True, "rule_inputs": 16, "grown_from": 32})
        fresh = wide.state_dict()
        wide.load_state_dict(grow(old.state_dict(), fresh))
        with torch.no_grad():
            before, after = ask(old), ask(wide)
        for a, b in zip(before, after):
            np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-4, rtol=1e-5)
        # its optimiser carries on, and the new parts start to matter
        wider = torch.optim.AdamW(wide.parameters(), lr=1e-3)
        wider.load_state_dict(grow_optimiser(optimiser.state_dict(), old, wide))
        kept = wide.state_dict()["policy.start.weight"][:, 32:].clone()
        self.assertEqual(kept.abs().sum().item(), 0)
        logits, value = ask(wide)
        (logits.logsumexp(dim=1).sum() + value.sum()).backward()
        wider.step()
        self.assertGreater(wide.policy.start.weight[:, 32:].abs().sum().item(), 0)
        self.assertLess(wide.policy.start.weight[:, 32:].abs().max().item(), 5e-3)

    def test_a_network_saved_before_a_rule_was_added_plays_the_same(self):
        new = network(context=True, rule_inputs=RULE_INPUTS)
        old = {k: v[:, :-1] if k == "body.rules.weight" or k.endswith(".context.0.weight") else v for k, v in new.state_dict().items()}
        padded = add_rule_inputs(old)
        self.assertEqual({k: v.shape for k, v in padded.items()}, {k: v.shape for k, v in new.state_dict().items()})
        new.load_state_dict(padded)
        boards = torch.from_numpy(HnefataflEnv().reset()[0]["board"].astype(np.int64)).reshape(1, 121)
        rules = torch.rand(1, RULE_INPUTS)
        rules[0, -1] = 0
        other = rules.clone()
        other[0, -1] = 1  # the new rule changes nothing yet
        with torch.no_grad():
            a, b = (new(boards, torch.zeros(1, dtype=torch.long), r) for r in (rules, other))
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y)
        self.assertIs(type(add_rule_inputs(padded)), dict)
        self.assertTrue(all(torch.equal(v, padded[k]) for k, v in add_rule_inputs(padded).items()))

    def test_search_in_c_matches_search_through_python(self):
        boards, players = positions(40)
        fast = FastNet(network(context=True, rule_inputs=16), workers=3)
        rules = Rules.from_config(PHONE)
        a, b = Forest(40, PHONE, seed=5), Forest(40, PHONE, seed=5)
        a.start(boards, players, np.full(40, 32, np.int32))
        fast.run(a)
        self.assertEqual(len(a.finished()), 40)
        r = b.search(boards, players, 32, lambda *x: fast(*x, rules))
        np.testing.assert_array_equal(a.out.action, r.action)
        np.testing.assert_allclose(a.out.probs, r.probs, atol=1e-3)
        self.assertEqual(a.evaluated, b.evaluated)


if __name__ == "__main__":
    unittest.main()
