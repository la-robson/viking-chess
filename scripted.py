"""
Scripted players, used as training opponents and as evaluation baselines.

ScriptedAgent looks one move ahead and nothing more:
  1. if a move wins the game, play it;
  2. otherwise never play a move that loses the game on the spot;
  3. otherwise play the move that captures the most pieces (net of its own losses);
  4. otherwise play a random legal move.

It is weak by human standards, but it punishes the two blunders that random play
never punishes: leaving the king where it can be captured in one move, and leaving
the king a free run to a corner. An agent that cannot beat it has not learned the
basic tactics of the game.

HeuristicAgent looks one move further: it never leaves the opponent a winning
reply when it can avoid it, so it blocks a king's open line to a corner and keeps
its own king out of one-move captures. Among the safe moves it plays the one that
scores best under the hand-written evaluation in heuristics.py (material, the
king's room and escape routes, pressure on the king).
"""
import random
import subprocess

import numpy as np

from game import HnefataflEnv
from heuristics import potential_for, winning_moves


def try_move(env, action):
    """
    Plays `action` for the player to move, reads off the result and puts the
    position back. Returns (wins, loses, enemy pieces captured, own pieces lost).
    """
    board, player, step, seen = env.board.copy(), env.current_player, env.current_step, env.positions_seen
    env.positions_seen = dict(seen)  # a move that is only tried must not count as a repetition
    _, _, _, _, info = env.step(int(action))
    after = env.board

    attackers_lost = int((board == env.ATTACKER).sum() - (after == env.ATTACKER).sum())
    defenders_lost = int((board == env.DEFENDER).sum() - (after == env.DEFENDER).sum())
    attacker_won = info.get("is_attacker_win") == 1.0
    defender_won = info.get("is_defender_win") == 1.0

    env.board[:] = board
    env.current_player = player
    env.current_step = step
    env.positions_seen = seen

    if player == 0:
        return attacker_won, defender_won, defenders_lost, attackers_lost
    return defender_won, attacker_won, attackers_lost, defenders_lost


def one_move_wins(env, mask=None):
    """
    The legal actions that win the game immediately for the player to move.
    `mask` is accepted for compatibility and not needed: heuristics.winning_moves
    only tries the moves that can win.
    """
    return winning_moves(env)


class ScriptedAgent:
    """
    The one-ply player described above, with the same `predict` interface as a
    MaskablePPO model so it can stand in for one.

    `epsilon` is the probability of playing a random legal move instead, which
    gives a ladder of difficulty between random play (1.0) and the full script (0.0).
    """

    def __init__(self, rule_config=None, epsilon=0.0):
        self.env = HnefataflEnv(rule_config=rule_config)
        self.env.reset()
        self.epsilon = epsilon

    def predict(self, obs, action_masks=None, deterministic=False):
        env = self.env
        env.board[:] = np.asarray(obs["board"]).reshape(env.size, env.size)
        env.current_player = int(np.asarray(obs["current_player"]).reshape(-1)[0])
        env.current_step = 0
        env.positions_seen = {}

        mask = action_masks if action_masks is not None else env.valid_action_mask()
        legal = [int(a) for a in np.where(mask)[0]]
        if not legal:
            return 0, None
        random.shuffle(legal)

        if self.epsilon > 0 and random.random() < self.epsilon:
            return legal[0], None

        best_action, best_gain = None, None
        for action in legal:
            wins, loses, captured, lost = try_move(env, action)
            if wins:
                return action, None
            if loses:
                continue
            gain = captured - lost
            if best_gain is None or gain > best_gain:
                best_action, best_gain = action, gain

        # Every move loses: there is nothing better to do than play one.
        return (best_action if best_action is not None else legal[0]), None


def heuristic_player(rule_config=None, epsilon=0.0, noise=0.05):
    """
    The heuristic player: the C version when there is a compiler (the same player,
    about 400 times faster; see fast_engine.py), otherwise HeuristicAgent below.
    """
    try:
        from fast_engine import SearchAgent
    except (OSError, subprocess.CalledProcessError):
        return HeuristicAgent(rule_config, epsilon, noise)
    return SearchAgent(rule_config, epsilon=epsilon, noise=noise)


class HeuristicAgent:
    """
    The two-ply player described at the top of this file, with the same `predict`
    interface as a MaskablePPO model.

    For each legal move it plays the move on its own board and checks two things:
    whether the move wins, and whether the opponent then has a winning reply.
    Winning moves are played at once; moves that hand the opponent a win are
    dropped unless every move does. Among the rest it picks the highest
    heuristic score, breaking ties at random.

    `epsilon` is the probability of playing a random legal move instead (a
    ladder of difficulty, as for ScriptedAgent). `noise` adds uniform noise of
    that size to each score, so that it does not play the same game every time
    and a learner cannot simply memorise a line against it.
    """

    def __init__(self, rule_config=None, epsilon=0.0, noise=0.05):
        self.env = HnefataflEnv(rule_config=rule_config)
        self.env.reset()
        self.epsilon = epsilon
        self.noise = noise

    def predict(self, obs, action_masks=None, deterministic=False):
        env = self.env
        env.board[:] = np.asarray(obs["board"]).reshape(env.size, env.size)
        me = int(np.asarray(obs["current_player"]).reshape(-1)[0])
        env.current_player = me
        env.current_step = 0
        env.positions_seen = {}

        mask = action_masks if action_masks is not None else env.valid_action_mask()
        legal = [int(a) for a in np.where(np.asarray(mask).reshape(-1))[0]]
        if not legal:
            return 0, None
        if self.epsilon > 0 and random.random() < self.epsilon:
            return random.choice(legal), None

        wins = winning_moves(env)
        if wins:
            return random.choice(wins), None

        board = env.board.copy()
        best_safe, best_any = (None, -np.inf), (None, -np.inf)
        for action in legal:
            _, _, terminated, truncated, info = env.step(action)
            lost = info.get("is_defender_win" if me == 0 else "is_attacker_win") == 1.0
            if lost:
                score, safe = -np.inf, False
            else:
                score = potential_for(env.board, me) + self.noise * random.random()
                # env.step has handed the move to the opponent: can it win at once?
                safe = not winning_moves(env)
            env.board[:] = board
            env.current_player = me
            env.current_step = 0
            env.positions_seen = {}  # this player does not know what has been played before

            if safe and score > best_safe[1]:
                best_safe = (action, score)
            if score > best_any[1]:
                best_any = (action, score)

        choice = best_safe[0] if best_safe[0] is not None else best_any[0]
        return (choice if choice is not None else random.choice(legal)), None
