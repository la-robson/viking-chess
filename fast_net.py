"""
Python wrapper for net.c: the symmetric graph network on the processor.

    fast = FastNet(network)          # a PlayNetwork from networks.py, type "graph", symmetric
    logits, values = fast(boards, players, legal, count, rules)
    fast.run(forest)                 # finish every search in a tree_search.Forest
"""
import ctypes
import sys

import numpy as np

from fast_engine import compile_c
from tree_search import rules_array

_FLAGS = ("-framework", "Accelerate", "-DACCELERATE_NEW_LAPACK") if sys.platform == "darwin" else ()
_LIB = ctypes.CDLL(compile_c("net.c", "mcts.c", "engine.c", flags=_FLAGS))
_p, _i = ctypes.c_void_p, ctypes.c_int
_LIB.net_new.argtypes, _LIB.net_new.restype = [_p, _p, ctypes.c_int64, _p], _p
_LIB.net_free.argtypes = [_p]
_LIB.net_eval.argtypes = [_p, _i, _p, _p, _p, _p, _p, _i, _p, _p, _i, _i]
_LIB.mc_run.argtypes, _LIB.mc_run.restype = [_p, _p, _i], ctypes.c_int64


def supported(network):
    body = network.body
    return type(body).__name__ == "HnefataflGraph" and not body.attends and all(layer.symmetric for layer in body.layers)


class FastNet:
    def __init__(self, network, workers=40):
        if not supported(network):
            raise ValueError("net.c only runs symmetric graph networks without attention layers")
        # `workers` groups of games are shared out over the cores; more groups than cores evens out the load.
        self.workers, body, policy, value = workers, network.body, network.policy, network.value
        arrays = []
        put = lambda t: arrays.append(t.detach().cpu().float().numpy())
        linear = lambda m: (put(m.weight.T), put(m.bias))  # transposed: inputs x outputs
        put(body.piece.weight), put(body.place.weight)
        if body.rule_inputs:
            put(body.rules.weight.T), put(body.goal), put(body.special)
        put(body.norm.weight), put(body.norm.bias)
        context = body.layers[0].context is not None
        for layer in body.layers:
            put(layer.norm.weight), put(layer.norm.bias), put(layer.message.weight.T)
            linear(layer.axis), linear(layer.own), linear(layer.out)
            if context:
                linear(layer.context[0]), linear(layer.context[2])
        linear(policy.start), linear(policy.land)
        for m in (policy.start_bias, policy.land_bias):
            put(m.weight), put(m.bias)
        put(policy.distance)
        linear(value.squeeze), linear(value.net[0]), linear(value.net[2])
        flat = np.concatenate([a.reshape(-1) for a in arrays]).astype(np.float32)
        shape = np.array([body.channels, body.layers[0].message.out_features, len(body.layers), policy.start.out_features,
                          value.squeeze.out_features, value.net[0].out_features, value.share.shape[0], context, body.rule_inputs, body.grown_from], np.int32)
        orbit = body.orbit.cpu().numpy().astype(np.int32)
        self._n = _LIB.net_new(shape.ctypes.data, flat.ctypes.data, flat.size, orbit.ctypes.data)
        if not self._n:
            raise ValueError("net.c could not read these weights")

    def __del__(self):
        if getattr(self, "_n", None):
            _LIB.net_free(self._n)

    def __call__(self, boards, players, legal, count, rules, chunk=8):
        boards, players = np.ascontiguousarray(boards, np.int8), np.ascontiguousarray(players, np.int8)
        legal, count = np.ascontiguousarray(legal, np.int32), np.ascontiguousarray(count, np.int32)
        rules = rules_array(rules, len(boards))
        logits, values = np.zeros(legal.shape, np.float32), np.zeros(len(boards), np.float32)
        _LIB.net_eval(self._n, len(boards), boards.ctypes.data, players.ctypes.data, rules.ctypes.data, legal.ctypes.data, count.ctypes.data,
                      legal.shape[1], logits.ctypes.data, values.ctypes.data, chunk, self.workers)
        return logits, values

    def run(self, forest):
        """Runs every started search in the forest to its end. Returns how many positions were evaluated."""
        evaluated = _LIB.mc_run(forest._f, self._n, self.workers)
        forest.evaluated += evaluated
        return evaluated
