"""
Python side of mcts.c: network-guided search for many games at once.

    forest = Forest(games=256, rule_config=rules)
    result = forest.search(boards, players, sims, evaluate)

`evaluate(boards, players, legal, count)` returns (logits, values) for a batch of
positions: logits for the listed legal actions, and values in [-1, 1] for the
player to move. See `network_evaluator` for the one that calls a network.
"""
import ctypes
from types import SimpleNamespace

import numpy as np

from fast_engine import LIB, Rules, compile_c

_LIB = ctypes.CDLL(compile_c("mcts.c", "engine.c"))
_p, _i, _d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
_LIB.mc_new.argtypes, _LIB.mc_new.restype = [_i, _p, _d, _d, ctypes.c_uint64], _p
_LIB.mc_free.argtypes = [_p]
_LIB.mc_start.argtypes = [_p, _p, _p, _p, _i, _d]
_LIB.mc_collect.argtypes = [_p] * 6
_LIB.mc_apply.argtypes = [_p, _i, _p, _p, _i, _p]
_LIB.mc_finish.argtypes = [_p] * 8
_LIB.mc_explore.argtypes = [_p, _p]
_LIB.mc_legal.argtypes = [_i] + [_p] * 5
_LIB.mc_rules.argtypes = [_p, _i, _p]
_LIB.mc_twice.argtypes = [_p, _i, _i, _p]
_LIB.mc_hash.argtypes, _LIB.mc_hash.restype = [_p, _i], ctypes.c_uint64
LMAX = _LIB.mc_lmax()


class Forest:
    def __init__(self, games, rule_config=None, c_visit=50.0, c_scale=0.25, seed=0):
        self.games, self.rules = games, Rules.from_config(rule_config)
        self.game_rules = [self.rules] * games
        self._f = _LIB.mc_new(games, ctypes.addressof(self.rules), c_visit, c_scale, seed)
        self.boards = np.zeros((games, 121), np.int8)
        self.players = np.zeros(games, np.int8)
        self.legal = np.zeros((games, LMAX), np.int32)
        self.count, self.game = np.zeros(games, np.int32), np.zeros(games, np.int32)
        self.evaluated = 0  # positions sent to the network so far
        self.ready = np.zeros(games, np.uint8)
        self.out = SimpleNamespace(
            action=np.zeros(games, np.int32), value=np.zeros(games, np.float32), exact=np.zeros(games, np.int32),
            count=np.zeros(games, np.int32), actions=np.zeros((games, LMAX), np.int32), probs=np.zeros((games, LMAX), np.float32))

    # -- one search per game, each going at its own pace -------------------------
    def start(self, boards, players, sims, considered=16, noise=1.0):
        """Starts a search in every game with sims >= 0; games with -1 carry on with theirs."""
        _LIB.mc_start(self._f, boards.ctypes.data, players.ctypes.data, sims.ctypes.data, considered, noise)

    def finished(self):
        """The games whose search has just ended. Their results are in self.out until their next search ends."""
        o = self.out
        _LIB.mc_finish(self._f, self.ready.ctypes.data,
                       *(a.ctypes.data for a in (o.action, o.value, o.exact, o.count, o.actions, o.probs)))
        return np.flatnonzero(self.ready)

    def collect(self):
        """Runs every search until it needs the network. Returns how many positions are waiting."""
        return _LIB.mc_collect(self._f, self.boards.ctypes.data, self.players.ctypes.data, self.legal.ctypes.data,
                               self.count.ctypes.data, self.game.ctypes.data)

    def answer(self, m, evaluate):
        """Evaluates the first m waiting positions and passes the answers to their searches."""
        self.evaluated += m
        logits, values = evaluate(self.boards[:m], self.players[:m], self.legal[:m], self.count[:m])
        logits, values = np.ascontiguousarray(logits, np.float32), np.ascontiguousarray(values, np.float32)
        _LIB.mc_apply(self._f, m, self.game.ctypes.data, logits.ctypes.data, logits.shape[1], values.ctypes.data)

    def set_rules(self, game, rules):
        """Gives one game rules of its own (a fast_engine.Rules)."""
        self.game_rules[game] = rules
        _LIB.mc_rules(self._f, game, ctypes.addressof(rules))

    def set_explore(self, shares):
        """For the searches started from now on, the share of each game's first policy that is spread evenly over every move."""
        shares = np.ascontiguousarray(np.broadcast_to(np.asarray(shares, np.float32), (self.games,)))
        _LIB.mc_explore(self._f, shares.ctypes.data)

    def set_twice(self, game, hashes):
        """Positions (from position_hash) that a third visit would turn into a loss for the defenders."""
        hashes = np.asarray(hashes, np.uint64)
        _LIB.mc_twice(self._f, game, len(hashes), hashes.ctypes.data)

    def __del__(self):
        if getattr(self, "_f", None):
            _LIB.mc_free(self._f)

    def search(self, boards, players, sims, evaluate, considered=16, noise=1.0):
        """
        Searches every position with `sims` simulations (a number, or one per game;
        0 skips the game). Returns arrays: action, value (for the player to move),
        exact (+1 or -1 when the result is proven), and the improved policy as
        count, actions and probs.
        """
        boards = np.ascontiguousarray(boards, np.int8).reshape(self.games, 121)
        players = np.ascontiguousarray(players, np.int8)
        sims = np.ascontiguousarray(np.broadcast_to(np.asarray(sims, np.int32), (self.games,)))
        _LIB.mc_start(self._f, boards.ctypes.data, players.ctypes.data, sims.ctypes.data, considered, noise)
        while m := self.collect():
            self.answer(m, evaluate)
        r = SimpleNamespace(action=np.zeros(self.games, np.int32), value=np.zeros(self.games, np.float32),
                            exact=np.zeros(self.games, np.int32), count=np.zeros(self.games, np.int32),
                            actions=np.zeros((self.games, LMAX), np.int32), probs=np.zeros((self.games, LMAX), np.float32))
        r.nodes = _LIB.mc_finish(self._f, None, *(a.ctypes.data for a in (r.action, r.value, r.exact, r.count, r.actions, r.probs)))
        return r


def position_hash(board, player):
    return _LIB.mc_hash(board.ctypes.data, player)


def legal_lists(boards, players, rules):
    """
    (legal actions padded with 0 to LMAX, how many) for many positions. `rules` is a
    Rules for all of them, or one each in any form rules_array takes.
    """
    rules = rules_array(rules, len(boards))
    boards, players = np.ascontiguousarray(boards, np.int8), np.ascontiguousarray(players, np.int8)
    legal, count = np.empty((len(boards), LMAX), np.int32), np.empty(len(boards), np.int32)
    _LIB.mc_legal(len(boards), boards.ctypes.data, players.ctypes.data, rules.ctypes.data, legal.ctypes.data, count.ctypes.data)
    return legal, count


def rules_array(rules, count=None):
    """An array of C Rules: from one Rules (repeated `count` times), a list of them, or rows from Rules.row()."""
    if isinstance(rules, Rules):
        return np.tile(rules.row(), (count, 1))
    if isinstance(rules, np.ndarray):
        return np.ascontiguousarray(rules, np.int32)
    return np.stack([r.row() for r in rules])


def rule_vectors(rows):
    """Rules rows as the numbers a network reads (the same as Rules.vector())."""
    rows = np.asarray(rows)
    return np.concatenate([rows[:, :1] == np.arange(3), rows[:, 1:] != 0], axis=1).astype(np.float32)


class HandEvaluator:
    """Guides the search with a hand-written evaluation instead of a network (for tests and baselines)."""

    def __init__(self, rule_config=None):
        self.rules = Rules.from_config(rule_config)

    def __call__(self, boards, players, legal, count):
        values = np.empty(len(boards), np.float32)
        for k in range(len(boards)):
            p = LIB.points(boards[k].ctypes.data, int(players[k]), ctypes.addressof(self.rules))
            values[k] = np.tanh((p if players[k] == 0 else -p) / 12.0)
        return np.zeros((len(boards), LMAX), np.float32), values
