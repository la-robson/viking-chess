"""
Checks that deepen.py's bigger network plays exactly like the one it was made from, in
PyTorch and in C, and that its new layers can learn.

    python -m unittest test_deepen
"""
import unittest

import numpy as np
import torch

from deepen import deepen
from fast_net import FastNet
from networks import build_network
from rules import COPENHAGEN, HISTORICAL
from fast_engine import Engine, Rules
from selfplay import start_board
from tree_search import legal_lists, rule_vectors, rules_array

SMALL = {"type": "graph", "channels": 32, "blocks": 3, "symmetric": True, "context": True, "rule_inputs": 16}
BIG = {**SMALL, "blocks": 5}


def positions(count, seed=0):
    rng, out = np.random.default_rng(seed), []
    for k in range(count):
        config = (HISTORICAL, COPENHAGEN)[k % 2]
        engine, board, player = Engine(config), start_board(), 0
        for _ in range(int(rng.integers(0, 60))):
            before = board.copy()
            if engine.play(board, player, int(rng.choice(engine.legal(board, player)))):
                board = before
                break
            player = 1 - player
        out.append((board, player, Rules.from_config(config)))
    boards, players, rules = zip(*out)
    return np.stack(boards), np.array(players, np.int8), rules_array(list(rules))


class Deepen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        cls.small = build_network(SMALL).eval()
        with torch.no_grad():  # a trained network's layers do something
            for layer in cls.small.body.layers:
                layer.out.weight.normal_(0, 0.1)
        cls.big = build_network(BIG).eval()
        cls.big.load_state_dict(deepen(cls.small.state_dict(), SMALL, BIG))
        cls.boards, cls.players, cls.rules = positions(24)

    def ask(self, network):
        with torch.no_grad():
            return network(torch.from_numpy(self.boards.astype(np.int64)), torch.from_numpy(self.players), torch.from_numpy(rule_vectors(self.rules)))

    def test_same_answers(self):
        for a, b in zip(self.ask(self.small), self.ask(self.big)):
            self.assertLess((a - b).abs().max().item(), 1e-6)

    def test_same_answers_in_c(self):
        legal, count = legal_lists(self.boards, self.players, self.rules)
        (la, va), (lb, vb) = (FastNet(n)(self.boards, self.players, legal, count, self.rules) for n in (self.small, self.big))
        self.assertLess(np.abs(la - lb).max(), 1e-5)
        self.assertLess(np.abs(va - vb).max(), 1e-5)
        self.assertGreater(np.abs(va).max(), 1e-3)

    def test_new_layers_learn(self):
        network = build_network(BIG)
        network.load_state_dict(deepen(self.small.state_dict(), SMALL, BIG))
        logits, values = network(torch.from_numpy(self.boards.astype(np.int64)), torch.from_numpy(self.players), torch.from_numpy(rule_vectors(self.rules)))
        (logits.logsumexp(1).mean() + values.square().mean()).backward()
        for layer in network.body.layers[3:]:
            self.assertGreater(layer.out.weight.grad.abs().max().item(), 0)

    def test_refuses_other_changes(self):
        for other in ({**BIG, "channels": 48}, {**SMALL, "blocks": 2}):
            with self.assertRaises(ValueError):
                deepen(self.small.state_dict(), SMALL, other)


if __name__ == "__main__":
    unittest.main()
