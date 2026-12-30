"""
Python wrapper for engine.c: the rules, the heuristic player and a deeper search,
hundreds of times faster than the Python versions.

The C file is compiled with the system compiler the first time it is needed, into
build/ (not in git). game.py remains the reference implementation of the rules;
test_engine.py checks that this one agrees with it.
"""
import ctypes
import hashlib
import os
import random
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = {"4_way": 0, "2_way_always": 1, "2_way_outside_throne": 2}


class Rules(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in
                ("king_mode", "edge", "corner", "edge_king", "throne_pass", "king_armed", "sandwich", "beside_throne",
                 "escape_edge", "encircle", "shieldwall", "fort", "repetition", "guard")]

    @classmethod
    def from_config(cls, config):
        c = config or {}
        edge = c.get("edge_is_anvil", True)  # True, False or "king"
        return cls(MODES[c.get("king_capture_mode", "4_way")], edge is True, bool(c.get("corner_is_anvil", True)), bool(edge),
                   bool(c.get("throne_is_passable", True)), bool(c.get("king_is_armed", False)),
                   bool(c.get("sandwich_is_fatal", True)), bool(c.get("king_beside_throne_needs_all_sides", False)),
                   c.get("escape", "corner") == "edge", bool(c.get("encirclement_wins", False)), bool(c.get("shieldwall", False)),
                   bool(c.get("edge_fort_wins", False)), c.get("repetition", "allowed") == "defender_loses", bool(c.get("guard_falls_beside_king", False)))

    def row(self):
        """The rules as 14 integers, laid out as in C: rows of these are an array of Rules."""
        return np.array([getattr(self, name) for name, _ in self._fields_], np.int32)

    def vector(self):
        """The rules as numbers, for a network."""
        out = np.zeros(16, np.float32)
        LIB.rules_vector(ctypes.addressof(self), out.ctypes.data)
        return out


def compile_c(source, *includes, flags=()):
    """Compiles a C file next to this one into build/ (once per version of the code) and returns the path."""
    tag = hashlib.sha256()
    for name in (source, *includes):
        with open(os.path.join(HERE, name), "rb") as f:
            tag.update(f.read())
    folder = os.path.join(HERE, "build")
    target = os.path.join(folder, f"{source.removesuffix('.c')}_{tag.hexdigest()[:12]}.so")
    if not os.path.exists(target):
        os.makedirs(folder, exist_ok=True)
        handle, partial = tempfile.mkstemp(dir=folder, suffix=".so")
        os.close(handle)
        try:
            subprocess.run(["cc", "-O3", "-std=gnu11", *flags, "-shared", "-fPIC", "-o", partial, os.path.join(HERE, source), "-lm"], check=True)
            os.replace(partial, target)  # safe when several processes compile at once
        finally:
            if os.path.exists(partial):
                os.remove(partial)
    return target


def _load():
    lib = ctypes.CDLL(compile_c("engine.c"))
    p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    lib.potential.argtypes, lib.potential.restype = [p, p], d
    lib.rules_vector.argtypes, lib.rules_vector.restype = [p, p], None
    lib.legal_actions.argtypes = [p, i, p, p]
    lib.points.argtypes, lib.points.restype = [p, i, p], d
    lib.play.argtypes = [p, i, i, p]
    lib.winning_actions.argtypes = [p, i, p, p]
    lib.heuristic_scores.argtypes = [p, i, p, p, p, p]
    lib.heuristic_move.argtypes = [p, i, p, d, d, p]
    lib.search_move.argtypes = [p, i, p, i, i, d, d, ctypes.c_int64, p, p, p]
    return lib


LIB = _load()


class Engine:
    """The rules for one rule_config. Boards are C-contiguous int8 arrays of 121 squares."""

    def __init__(self, rule_config=None):
        self.rules = Rules.from_config(rule_config)
        self._r = ctypes.addressof(self.rules)
        self._actions = np.zeros(512, dtype=np.int32)

    def legal(self, board, player):
        n = LIB.legal_actions(board.ctypes.data, player, self._r, self._actions.ctypes.data)
        return np.sort(self._actions[:n])

    def play(self, board, player, action):
        """Plays on `board` in place. Returns 0 (goes on), 1 (attacker won) or 2 (defender won)."""
        return LIB.play(board.ctypes.data, player, int(action), self._r)

    def points(self, board, mover):
        """The phone game's evaluation, for the attacker, with `mover` to move."""
        return LIB.points(board.ctypes.data, mover, self._r)

    def winning(self, board, player):
        n = LIB.winning_actions(board.ctypes.data, player, self._r, self._actions.ctypes.data)
        return sorted(self._actions[:n].tolist())

    def scores(self, board, player):
        score, safe = np.zeros(512), np.zeros(512, dtype=np.int8)
        n = LIB.heuristic_scores(board.ctypes.data, player, self._r, self._actions.ctypes.data,
                                 score.ctypes.data, safe.ctypes.data)
        return self._actions[:n].copy(), score[:n], safe[:n].astype(bool)


_DEFAULT = Rules.from_config(None)


def potential(board, rules=_DEFAULT):
    return LIB.potential(board.ctypes.data, ctypes.addressof(rules))


EVALUATIONS = {"potential": 0, "points": 1, "hunter": 2, "rusher": 3, "wall": 4, "edge": 5}


class SearchAgent:
    """
    The heuristic player's evaluation with a deeper look ahead, with the same
    `predict` interface as the other players. depth=None plays exactly like
    scripted.HeuristicAgent; depth=2 or more searches that many moves beyond
    the position, always counting an immediate win at the horizon. evaluation is
    "potential" (heuristics.py), "points" (the phone game's, phone/engine.js), or a
    style: points with a strong taste added (see `styled` in engine.c).
    """

    def __init__(self, rule_config=None, depth=None, epsilon=0.0, noise=0.05, budget=2_000_000, seed=None,
                 evaluation="potential"):
        self.evaluation = EVALUATIONS[evaluation]
        self.engine, self.depth, self.epsilon, self.noise, self.budget = Engine(rule_config), depth, epsilon, noise, budget
        self.rng = ctypes.c_uint64(random.getrandbits(64) if seed is None else seed)
        self.value, self.nodes = ctypes.c_double(), ctypes.c_int64()

    def move(self, board, player, avoid=()):
        """
        The chosen action. `avoid` holds hashes (tree_search.position_hash) of positions
        this player must not bring about, for the repetition rule.
        """
        if avoid:
            from tree_search import position_hash
            kept = self.epsilon
            try:
                for attempt in range(12):
                    action, after = self.move(board, player), board.copy()
                    self.engine.play(after, player, action)
                    if position_hash(after, 1 - player) not in avoid:
                        break
                    self.epsilon = 0.0 if attempt < 6 else 1.0  # shuffle among near-equal moves, then take any
            finally:
                self.epsilon = kept
            return action
        r = ctypes.byref(self.rng)
        if self.depth is None:
            return LIB.heuristic_move(board.ctypes.data, player, self.engine._r, self.epsilon, self.noise, r)
        return LIB.search_move(board.ctypes.data, player, self.engine._r, self.evaluation, self.depth, self.epsilon, self.noise,
                               self.budget, r, ctypes.byref(self.value), ctypes.byref(self.nodes))

    def predict(self, obs, action_masks=None, deterministic=False):
        board = np.ascontiguousarray(obs["board"], dtype=np.int8)
        return self.move(board, int(np.asarray(obs["current_player"]).reshape(-1)[0])), None
