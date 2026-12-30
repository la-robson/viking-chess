"""
AlphaZero-style training: a network plays itself with tree search and learns from
what the search found and from who won.

Unlike train.py, nothing here imitates a hand-written player, so the network can
find ideas nobody wrote down. It can start from a warm start (imitate.py) to skip
the stage of random play. Every game may have its own rules (`rule_mix`): the network
is told them, so one network learns to play many variants.

Two things happen at once:
  - the processor plays: a few hundred games, each move chosen by a search guided by
    the network (net.c). One move in four gets a full search, whose improved policy is
    a training target; the rest get a quick one, which gives more games, and so more
    results, for the same work (Wu, "Accelerating Self-Play Learning in Go", 2019);
  - the GPU learns from a buffer of recent positions: the search's policy, and a mix
    of the final result and the search's own estimate for the value. The players use a
    running average of the weights, refreshed every few seconds.

The run pauses by itself while the laptop is on battery or too hot, and saves its
state regularly, so it can be stopped at any time and continued.

    python selfplay.py --config experiments/configs/S1.yaml --hours 6
"""
import argparse
import copy
import fcntl
import json
import os
import queue
import re
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from fast_engine import Engine, Rules
from fast_net import FastNet, supported
from game import HnefataflEnv
from graph_net import symmetries
from networks import add_rule_inputs, build_network, widen_rules
from rules import RULE_SETS, random_rules
from tree_search import LMAX, Forest, legal_lists, position_hash, rule_vectors, rules_array

KEEP = 48  # policy entries stored per position


def start_board(rules=None):
    env = HnefataflEnv(rule_config=rules)
    env.reset()
    return env.board.reshape(-1).copy()


class Table:
    """Many games side by side, each with its own rules, including the repetition rule."""

    def __init__(self, games, max_plies):
        self.start, self.max_plies = start_board(), max_plies
        self.boards = np.tile(self.start, (games, 1))
        self.players, self.plies = np.zeros(games, np.int8), np.zeros(games, np.int32)
        self.names, self.engines = [None] * games, [None] * games
        self.seen, self.twice = [{} for _ in range(games)], [set() for _ in range(games)]

    def reset(self, g, name, engine, board=None):
        self.boards[g], self.players[g], self.plies[g] = self.start if board is None else board, 0, 0
        self.names[g], self.engines[g] = name, engine
        self.seen[g], self.twice[g] = {position_hash(self.boards[g], 0): 1}, set()

    def play(self, g, action):
        """Plays a move. Returns 0 (goes on), 1 (attacker won), 2 (defender won) or 3 (drawn by length)."""
        result = self.engines[g].play(self.boards[g], int(self.players[g]), action)
        self.players[g] = 1 - self.players[g]
        self.plies[g] += 1
        if not result and self.engines[g].rules.repetition:
            h = position_hash(self.boards[g], int(self.players[g]))
            times = self.seen[g][h] = self.seen[g].get(h, 0) + 1
            if times == 2:
                self.twice[g].add(h)
            elif times >= 3:
                result = 1
        return result or (3 if self.plies[g] >= self.max_plies else 0)


class Evaluator:
    """Answers the search's questions with a network through PyTorch (for networks net.c cannot run)."""
    BATCHES = (32, 64, 128, 256, 384, 512, 1024, 2048)  # fixed shapes: the GPU compiles each shape once

    def __init__(self, network, device):
        self.network, self.device = network.eval(), device

    def __call__(self, boards, players, legal, count, rules):
        m = len(boards)
        size = next(b for b in self.BATCHES if b >= m)
        width = int(-(-int(count.max()) // 64) * 64)
        to = lambda a: torch.from_numpy(np.concatenate([a, np.zeros((size - m, *a.shape[1:]), a.dtype)]) if size > m else a).to(self.device)
        with torch.no_grad():
            logits, values = self.network(to(boards), to(players), to(rule_vectors(rules_array(rules, m))))
            both = torch.cat([logits.gather(1, to(legal[:, :width].astype(np.int64))), values[:, None]], dim=1).float().cpu().numpy()
        return both[:m, :-1], both[:m, -1]

    def run(self, forest):
        rows = rules_array(forest.game_rules)
        while m := forest.collect():
            forest.answer(m, lambda *x: self(*x, rows[forest.game[:m]]))


def player_for(network, device="cpu"):
    """The fastest way to run this network's searches."""
    return FastNet(network) if supported(network) else Evaluator(network, device)


class Buffer:
    """The most recent positions, as arrays."""
    FIELDS = ("board", "player", "rules", "actions", "probs", "root", "result")

    def __init__(self, size):
        self.size, self.n, self.at = size, 0, 0
        self.board, self.player, self.rules = np.zeros((size, 121), np.int8), np.zeros(size, np.int8), np.zeros((size, len(Rules._fields_)), np.int8)
        self.actions, self.probs = np.zeros((size, KEEP), np.int32), np.zeros((size, KEEP), np.float32)
        self.root, self.result = np.zeros(size, np.float32), np.zeros(size, np.float32)

    def add(self, rows):
        for board, player, rules, actions, probs, root, result in rows:
            i, k = self.at, len(actions)
            self.board[i], self.player[i], self.rules[i], self.root[i], self.result[i] = board, player, rules, root, result
            self.actions[i], self.probs[i] = 0, 0
            self.actions[i, :k], self.probs[i, :k] = actions, probs
            self.at, self.n = (i + 1) % self.size, min(self.n + 1, self.size)

    def state(self):
        return {k: getattr(self, k)[:self.n] for k in self.FIELDS} | {"at": self.at}

    def restore(self, state):
        self.n, self.at = len(state["board"]), int(state["at"])
        for k in self.FIELDS:
            getattr(self, k)[:self.n] = widen_rules(state[k]) if k == "rules" else state[k]


class SelfPlay:
    """A set of games that a network plays against itself."""

    def __init__(self, cfg, seed):
        g = cfg["games"]
        self.cfg, self.rng = cfg, np.random.default_rng(seed)
        self.table, self.forest = Table(g, cfg["max_plies"]), Forest(g, None, c_scale=cfg["c_scale"], seed=seed)
        self.mix = [(name, share) for name, share in cfg["rule_mix"].items()]
        self.fixed = {name: Engine(RULE_SETS[name]) for name, _ in self.mix if name != "random"}
        self.full, self.history, self.moves, self.left_out = np.zeros(g, bool), [None] * g, [None] * g, [None] * g
        self.sure, self.to_the_end, self.called = np.zeros(g, int), np.zeros(g, bool), np.zeros(g, int)  # see _decided
        for k in range(g):
            self._new_game(k)
        self._begin()

    def _new_game(self, g):
        shares = np.array([s for _, s in self.mix], float)
        name = self.mix[self.rng.choice(len(self.mix), p=shares / shares.sum())][0]
        engine = self.fixed[name] if name in self.fixed else Engine(random_rules(self.rng))
        board, self.left_out[g] = self.table.start.copy(), []
        if self.rng.random() < self.cfg.get("handicap", {}).get(name, 0):  # 1 to 4 attackers fewer, any of them
            self.left_out[g] = sorted(self.rng.choice(np.flatnonzero(board == 1), self.rng.integers(1, 5), replace=False).tolist())
            board[self.left_out[g]] = 0
        self.table.reset(g, name, engine, board)
        self.forest.set_rules(g, engine.rules)
        self.forest.set_twice(g, [])
        self.history[g], self.moves[g] = [], []
        self.sure[g], self.called[g] = 0, 0
        self.to_the_end[g] = "stop_when_sure" not in self.cfg or self.rng.random() < self.cfg["stop_when_sure"]["play_on"]

    def _decided(self, g):
        """
        Has the search been sure of the same winner for several moves in a row? Returns 1 (attackers), 2 (defenders) or 0.
        With the setting stop_when_sure, such games end there and count as won, so that the work goes to open games.
        A share of them, `play_on`, goes on to the end, to practise finishing and to see how often the call is wrong.
        """
        rule = self.cfg.get("stop_when_sure")
        if not rule:
            return 0
        value = float(self.forest.out.value[g]) * (1 if self.table.players[g] == 0 else -1)  # for the attackers
        side = 1 if value >= rule["at"] else -1 if value <= -rule["at"] else 0
        self.sure[g] = self.sure[g] + side if side * self.sure[g] > 0 else side
        return 0 if abs(self.sure[g]) < rule["moves"] else 1 if side > 0 else 2

    def _begin(self):
        """Starts the next search in every game."""
        self.full[:] = self.rng.random(len(self.full)) < self.cfg["full_share"]
        sims = np.where(self.full, self.cfg["full_sims"], self.cfg["quick_sims"]).astype(np.int32)
        self.forest.set_explore(np.where(self.full, self.cfg.get("explore", 0.0), 0.0))
        self.forest.start(self.table.boards, self.table.players, sims, self.cfg["considered"], 1.0)

    def _advance(self, g):
        """Plays the move the search chose in game g. Returns (training rows, a record of the game) if it ended."""
        out, n, table = self.forest.out, self.forest.out.count[g], self.table
        if n and (self.full[g] or out.exact[g]):  # n is 0 when the player has no legal move, and has lost
            order = np.argsort(-out.probs[g, :n])[:KEEP]
            p = out.probs[g, order]
            self.history[g].append((table.boards[g].copy(), int(table.players[g]), out.actions[g, order].copy(), p / p.sum(), float(out.value[g])))
        self.moves[g].append(int(out.action[g]))
        winner, earlier = self._decided(g), self.called[g]
        self.called[g] = earlier or winner  # the first call
        before = len(table.twice[g])
        result = table.play(g, out.action[g])
        stopped = not result and winner and not self.to_the_end[g]
        if stopped:
            result = winner
        if not result:
            if len(table.twice[g]) != before:
                self.forest.set_twice(g, sorted(table.twice[g]))
            return None
        score = {1: 1.0, 2: -1.0, 3: 0.0}[result]  # for the attacker
        row = table.engines[g].rules.row()
        rows = [(b, p, row, a, q, v, score if p == 0 else -score) for b, p, a, q, v in self.history[g]]
        game = {"rules": table.names[g], "result": result % 3, "plies": int(table.plies[g]), "moves": self.moves[g]}
        if table.names[g] == "random":
            game["rule_row"] = row.tolist()
        if self.left_out[g]:
            game["left_out"] = self.left_out[g]  # squares whose attacker was missing at the start
        if stopped:
            game["stopped"] = True  # ended early: the search was sure of the result
        elif earlier:
            game["called"] = int(earlier)  # the winner the search was sure of, in a game played on after that
        self._new_game(g)
        return rows, game

    def step(self, player):
        """One move in every game. Returns the training rows and records of the games that ended."""
        player.run(self.forest)
        rows, games = [], []
        for g in self.forest.finished():
            if ended := self._advance(g):
                rows += ended[0]
                games.append(ended[1])
        self._begin()
        return rows, games


def losses(network, buffer, idx, device, turns):
    """Policy loss over the legal moves, value loss, and how often the top move matches the search's."""
    boards, actions, rules = buffer.board[idx], buffer.actions[idx], buffer.rules[idx].astype(np.int32)
    if turns is not None:  # networks without built-in symmetry see each position turned at random
        perm = turns[np.random.randint(8, size=len(idx))]
        turned = np.empty_like(boards)
        np.put_along_axis(turned, perm, boards, axis=1)
        boards = turned
        actions = np.take_along_axis(perm, actions // 121, 1) * 121 + np.take_along_axis(perm, actions % 121, 1)
    legal, count = legal_lists(boards, buffer.player[idx], rules)
    width = int(-(-int(count.max()) // 64) * 64)
    to = lambda a, t=None: torch.from_numpy(np.ascontiguousarray(a)).to(device, dtype=t)
    logits, values = network(to(boards), to(buffer.player[idx]), to(rule_vectors(rules)))
    scores = logits.gather(1, to(legal[:, :width], torch.int64))
    scores = scores.masked_fill(torch.arange(width, device=device)[None] >= to(count)[:, None], -1e9)
    probs = to(buffer.probs[idx])
    log_p = logits.gather(1, to(actions, torch.int64)) - torch.logsumexp(scores, dim=1, keepdim=True)
    policy = -(probs * log_p).sum(dim=1).mean()
    entropy = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=1).mean()
    z = to(buffer.result[idx])
    value = F.mse_loss(values, 0.5 * z + 0.5 * to(buffer.root[idx]))
    match = (to(legal[:, :width], torch.int64).gather(1, scores.argmax(1, keepdim=True)).squeeze(1) == to(actions[:, 0])).float().mean()
    return policy, policy - entropy, value, F.mse_loss(values, z), match


def held_back(any_power=False, floor=15):
    """
    Why training should wait, or None: on battery (with any_power, only once the charge is
    down to `floor` percent), or macOS is throttling for heat.
    """
    read = lambda what: subprocess.run(["pmset", "-g", what], capture_output=True, text=True).stdout
    battery = read("batt")
    if "Battery Power" in battery:
        charge = re.search(r"(\d+)%", battery)
        if not any_power:
            return "on battery"
        if charge and int(charge[1]) <= floor:
            return f"battery at {charge[1]}%"
    limits = [int(l.split("=")[-1]) for l in read("therm").splitlines() if "CPU_Speed_Limit" in l]
    return "too hot" if any(x < 80 for x in limits) else None


def match(player, opponent, rules, games, sims, seed=0, max_plies=300, c_scale=0.25, opening=2, rival_sims=None, board=None, varied=0, record=None):
    """
    A network (with search, no noise) against another player under one rule set, half the
    games as each side. `player` has run(forest), as from player_for(). `opponent` is
    another such player, or a function (rules, seed) -> player with move(board, side, avoid).
    With `rival_sims` the opposing network searches that many positions per move instead of `sims`.
    `board` is the position the games start from, if not the usual one.
    Openings are varied by a few random moves, each played once from each side. To let the networks
    choose their own, use opening=0 and `varied`: that many moves are then played with the noise of training.
    Pass a list as `record` to get the moves of every game, in the same order as the scores.
    Returns the score of every game as attacker, of every game as defender, and mean plies.
    """
    engine, half, rng = Engine(rules), games // 2, np.random.default_rng(seed)
    table, score, live = Table(games, max_plies), np.full(games, 0.5), np.ones(games, bool)
    side, started = np.array([0] * half + [1] * half), []  # the network's side; the opening moves of each pair of games
    for g in range(half):
        while True:
            line, b, p = [], start_board() if board is None else board.copy(), 0
            for _ in range(opening):
                line.append(int(rng.choice(engine.legal(b, p))))
                if engine.play(b, p, line[-1]):
                    break
                p = 1 - p
            else:
                if not engine.winning(b, p):
                    break
        started.append(line)
        for k in (g, g + half):
            table.reset(k, None, engine, board)
            for action in line:
                table.play(k, action)
    lines = [[] for _ in range(games)] if record is None else record
    if record is not None:
        record += [list(line) for line in started * 2]
    networks = [player] + ([opponent] if hasattr(opponent, "run") else [])
    forests = [Forest(games, rules, c_scale=c_scale, seed=seed + k) for k in range(len(networks))]
    others = None if len(networks) == 2 else [opponent(rules, seed * 1000 + g) for g in range(games)]
    with ThreadPoolExecutor(8) as threads:  # the C players run outside Python's lock
        while live.any():
            noise = 1.0 if table.plies.max() < varied else 0.0
            mine, actions = live & (table.players == side), np.zeros(games, np.int32)
            for net, forest, turn, size in zip(networks, forests, (mine, live & ~mine), (sims, rival_sims or sims)):
                if turn.any():
                    forest.start(table.boards, table.players, np.where(turn, size, 0).astype(np.int32), 16, noise)
                    net.run(forest)
                    forest.finished()
                    actions[turn] = forest.out.action[turn]
            if others:
                theirs = np.flatnonzero(live & ~mine)
                move = lambda g: others[g].move(table.boards[g], int(table.players[g]), table.twice[g] if table.players[g] == 1 else ())
                for g, action in zip(theirs, threads.map(move, theirs)):
                    actions[g] = action
            for g in np.flatnonzero(live):
                before, result = len(table.twice[g]), table.play(g, actions[g])
                lines[g].append(int(actions[g]))
                if result:
                    live[g], score[g] = False, 0.5 if result == 3 else float(result - 1 == side[g])
                elif len(table.twice[g]) != before:
                    for forest in forests:
                        forest.set_twice(g, sorted(table.twice[g]))
    return score[:half], score[half:], table.plies.mean()


class Actor(threading.Thread):
    """Plays games on the processor and hands over the finished ones."""

    def __init__(self, games, player):
        super().__init__(daemon=True)
        self.games, self.player, self.out = games, player, queue.Queue()
        self.go, self.stop, self.error, self.busy = threading.Event(), False, None, 0.0
        self.go.set()

    def run(self):
        try:
            while not self.stop:
                self.go.wait()
                started = time.time()
                self.out.put(self.games.step(self.player))
                self.busy += time.time() - started
        except Exception as error:  # reported by the main thread
            self.error = error


def next_time(clock, now=None):
    """When the clock next shows "HH:MM", in seconds since 1970."""
    now = time.time() if now is None else now
    hour, minute = map(int, clock.split(":"))
    then = time.mktime((*time.localtime(now)[:3], hour, minute, 0, 0, 0, -1))
    return then if then > now else then + 86400


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--until", metavar="HH:MM", help="Stop at this time of day at the latest; pauses do not move it, as they do --hours")
    parser.add_argument("--name", default=None, help="Run folder under runs/ (default: the config's name). An existing run is continued.")
    parser.add_argument("--any-power", action="store_true", help="Do not pause on battery")
    parser.add_argument("--battery-floor", type=int, default=15, help="With --any-power: save, pause and let the laptop sleep at this charge, until it is plugged in")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    folder = os.path.join("runs", "selfplay_" + (args.name or os.path.splitext(os.path.basename(args.config))[0]))
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    network = build_network(cfg["network"]).to(device)
    optimiser = torch.optim.AdamW(network.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    buffer, latest = Buffer(cfg["buffer"]), os.path.join(folder, "latest.pt")
    round_ = played = steps = positions = 0
    if os.path.exists(latest):
        saved = torch.load(latest, map_location=device, weights_only=False)
        before = [p.shape for p in saved["network"].values()]
        network.load_state_dict(add_rule_inputs(saved["network"]))
        if before == [p.shape for p in network.state_dict().values()]:
            optimiser.load_state_dict(saved["optimiser"])
        else:  # a rule was added since: its running averages start again
            print("The network has more rule inputs than when it was saved: starting a new optimiser")
        round_, played, steps, positions = (saved[k] for k in ("round", "games", "steps", "positions"))
        average = copy.deepcopy(network)
        average.load_state_dict(add_rule_inputs(saved["average"]))
        with np.load(os.path.join(folder, "buffer.npz")) as state:
            buffer.restore(state)
        print(f"Continuing {folder} from round {round_}")
    else:
        if cfg.get("warm_start"):
            network.load_state_dict(add_rule_inputs(torch.load(cfg["warm_start"], map_location=device, weights_only=False)["network"]))
            print(f"Warm start from {cfg['warm_start']}")
        average = copy.deepcopy(network)
    snapshot = lambda: player_for(copy.deepcopy(average).to("cpu") if supported(average) else copy.deepcopy(average), device)
    print(f"{folder}: {sum(p.numel() for p in network.parameters()) / 1000:.0f}k parameters, {cfg['games']} games at once, "
          f"playing on the {'processor' if supported(average) else device}, learning on {device}", flush=True)
    turns = None if cfg["network"].get("symmetric", True) and cfg["network"]["type"] == "graph" else symmetries()

    actor = Actor(SelfPlay(cfg, cfg.get("seed", 0) + 1000 * round_ + steps), snapshot())
    actor.start()
    awake = stay_awake()
    last = next_time(args.until) if args.until else float("inf")
    ends, checked, budget, stats, fresh, recent, calls = min(last, time.time() + 3600 * args.hours), 0.0, 0.0, [], 0, deque(maxlen=1500), deque(maxlen=500)
    mark = {"time": time.time(), "busy": 0.0, "evals": 0, "train": 0.0}
    while time.time() < ends or actor.out.qsize():
        if time.time() >= ends:
            actor.stop = True
        if actor.error:
            raise actor.error
        if time.time() - checked > 20:
            checked = time.time()
            if reason := held_back(args.any_power, args.battery_floor):
                actor.go.clear()
                save(folder, latest, network, average, optimiser, buffer, round_, played, steps, positions, cfg)
                awake.terminate()  # the laptop may sleep
                print(f"{time.strftime('%H:%M')} paused and saved: {reason}", flush=True)
                while held_back(args.any_power, args.battery_floor) and time.time() < last:
                    time.sleep(20)
                awake = stay_awake()
                print(f"{time.strftime('%H:%M')} resumed", flush=True)
                ends = min(last, ends + time.time() - checked)
                mark["time"] += time.time() - checked
                actor.go.set()
        while actor.out.qsize():
            rows, games = actor.out.get()
            buffer.add(rows)
            fresh, positions, played = fresh + len(rows), positions + len(rows), played + len(games)
            budget = min(budget + cfg["reuse"] * len(rows) / cfg["batch"], 2 * cfg["reuse"] * cfg["positions_per_round"] / cfg["batch"])
            calls.extend(g["called"] != g["result"] for g in games if "called" in g)
            recent.extend(("handicap" if "left_out" in g else g["rules"], g["result"], g["plies"]) for g in games)
            if games:
                with open(os.path.join(folder, "games.jsonl"), "a") as f:
                    f.writelines(json.dumps({"round": round_, **g}) + "\n" for g in games)
        if budget >= 1 and buffer.n >= cfg["min_buffer"]:
            started = time.time()
            rate = cfg["lr"] * min(1.0, (steps + 1) / cfg["warmup_steps"]) * 0.5 ** sum(positions >= p for p in cfg.get("halve_lr_at", []))
            for group in optimiser.param_groups:
                group["lr"] = rate
            for _ in range(min(int(budget), 8)):
                policy, gap, value, against_result, agree = losses(network, buffer, np.random.randint(buffer.n, size=cfg["batch"]), device, turns)
                optimiser.zero_grad()
                (policy + cfg["value_weight"] * value).backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimiser.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(average.parameters()), list(network.parameters()), 1 - cfg["ema"])
                stats.append(torch.stack([gap, value, against_result, agree]).detach())
                steps, budget = steps + 1, budget - 1
                if steps % cfg["refresh_every"] == 0:
                    actor.player = snapshot()
            mark["train"] += time.time() - started
        else:
            time.sleep(0.02)
        if fresh >= cfg["positions_per_round"]:
            round_, elapsed, evals = round_ + 1, time.time() - mark["time"], actor.games.forest.evaluated
            line = {"round": round_, "hours_left": round((ends - time.time()) / 3600, 2), "games": played, "positions": positions, "steps": steps,
                    "evals_per_s": round((evals - mark["evals"]) / elapsed), "positions_per_s": round(fresh / elapsed),
                    "learning_share": round(mark["train"] / elapsed, 2), "behind": round(budget)}
            for name in [*(n for n, _ in actor.games.mix), "handicap"]:
                r = [x for x in recent if x[0] == name]
                if r:
                    line[name] = {"attacker": round(np.mean([x[1] == 1 for x in r]), 2), "draw": round(np.mean([x[1] == 0 for x in r]), 2), "plies": round(np.mean([x[2] for x in r]))}
            if calls:
                line["wrong_calls"] = round(float(np.mean(calls)), 3)
            if stats:
                line |= dict(zip(("policy_kl", "value_loss", "result_mse", "top_move_match"), (round(x, 4) for x in torch.stack(stats).mean(dim=0).cpu().tolist())))
            print(json.dumps(line), flush=True)
            with open(os.path.join(folder, "metrics.jsonl"), "a") as f:
                f.write(json.dumps({"time": time.time(), **line}) + "\n")
            stats, fresh, mark = [], 0, {"time": time.time(), "busy": actor.busy, "evals": evals, "train": 0.0}
            if round_ % cfg["checkpoint_every"] == 0:
                torch.save({"network": average.state_dict(), "config": cfg, "round": round_, "games": played, "positions": positions}, os.path.join(folder, f"net_{round_:05d}.pt"))
            # The network every round, the recorded positions (about 0.3 GB) only with a checkpoint
            save(folder, latest, network, average, optimiser, buffer if round_ % cfg["checkpoint_every"] == 0 or not os.path.exists(os.path.join(folder, "buffer.npz")) else None, round_, played, steps, positions, cfg)
    actor.stop = True
    actor.join(timeout=30)
    awake.terminate()
    save(folder, latest, network, average, optimiser, buffer, round_, played, steps, positions, cfg)
    print("Time is up.")


def stay_awake():
    """Keeps the laptop from going to sleep by itself while this process runs."""
    return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def swap_in(new, path):
    """Puts a finished file in place of the old one. Survives a sudden power cut: one of the two is always whole."""
    with open(new, "rb") as f:
        fcntl.fcntl(f, fcntl.F_FULLFSYNC)  # onto the disk itself, not only its cache
    os.replace(new, path)


def save(folder, latest, network, average, optimiser, buffer, round_, played, steps, positions, cfg):
    torch.save({"network": network.state_dict(), "average": average.state_dict(), "optimiser": optimiser.state_dict(), "round": round_,
                "games": played, "steps": steps, "positions": positions, "config": cfg}, latest + ".tmp")
    swap_in(latest + ".tmp", latest)
    if buffer is not None:
        np.savez(os.path.join(folder, "buffer_new.npz"), **buffer.state())
        swap_in(os.path.join(folder, "buffer_new.npz"), os.path.join(folder, "buffer.npz"))


if __name__ == "__main__":
    main()
