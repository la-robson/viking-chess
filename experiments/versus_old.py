"""
Self-play networks (part two) against the agents of part one, under the rules part
one trained on (OLD_TRAINING), which the older agents play best.

Everyone samples moves from their policy, as evaluate.py does, so nobody looks
ahead. With --sims N the first player searches N positions a move instead, which
is how it is meant to play. "reward" is part one's headline number for a match
against the heuristic player: 10 x (score as attacker + score as defender - 1).

    python experiments/versus_old.py --net S1@15=runs/selfplay_S1/net_00015.pt --sims 0 64 \
        --against H0=runs/run_20260529_190703:340 H14a=pretrained_h14 heuristic
"""
import argparse
import csv
import os
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("OMP_NUM_THREADS", "1")
from fast_engine import Engine  # noqa: E402
from rules import OLD_TRAINING  # noqa: E402

FIELDS = ["player", "sims", "opponent", "games", "score", "margin95", "as_attacker", "as_defender", "reward", "plies"]


class OldAgent:
    """A pair of part-one models (attacker and defender), sampling from their policies."""

    def __init__(self, location, rng):
        folder, _, iteration = location.partition(":")
        name = f"models/ppo_{{}}_iter_{iteration}" if iteration else "bc_{}"  # trained, or imitation only
        self.models, self.rng = [load_old(os.path.join(folder, name.format(side))) for side in ("attacker", "defender")], rng

    def move(self, engine, board, side):
        from mcts import evaluate_state
        legal = engine.legal(board, side)
        mask = np.zeros(14641, np.int8)
        mask[legal] = 1
        probs = evaluate_state(self.models[side], {"board": board.reshape(11, 11).copy(), "current_player": side}, mask)[0][legal]
        return int(self.rng.choice(legal, p=probs / probs.sum()))


class Network:
    """A part-two network: its policy, sampled, or a search of `sims` positions."""

    def __init__(self, path, sims, rng):
        import torch
        self.torch, self.sims, self.rng = torch, sims, rng
        self.network, self.config = load_new(path)
        if sims:
            from fast_net import FastNet
            from tree_search import Forest
            self.net = FastNet(self.network, workers=1)
            self.forest = Forest(1, OLD_TRAINING, c_scale=self.config.get("c_scale", 0.25), seed=int(rng.integers(1 << 30)))

    def move(self, engine, board, side):
        if self.sims:
            self.forest.start(board.reshape(1, 121).copy(), np.array([side], np.int8), np.array([self.sims], np.int32), 16, 0.0)
            self.net.run(self.forest)
            self.forest.finished()
            return int(self.forest.out.action[0])
        torch, legal = self.torch, engine.legal(board, side)
        with torch.no_grad():
            logits, _ = self.network(torch.from_numpy(board.reshape(1, 121).astype(np.int64)), torch.tensor([side]), torch.from_numpy(engine.rules.vector())[None])
        z = logits[0].double().numpy()[legal]
        p = np.exp(z - z.max())
        return int(self.rng.choice(legal, p=p / p.sum()))


class Heuristic:
    def __init__(self, seed):
        from fast_engine import SearchAgent
        self.agent = SearchAgent(OLD_TRAINING, noise=0.05, seed=seed)

    def move(self, engine, board, side):
        return int(self.agent.move(board, side))


@lru_cache(maxsize=8)
def load_old(path):
    from sb3_contrib import MaskablePPO
    return MaskablePPO.load(path, device="cpu")


@lru_cache(maxsize=4)
def load_new(path):
    from networks import load_network
    return load_network(path)


def play(job):
    """Some games with the first player on one side: its scores and the games' lengths."""
    import torch
    torch.set_num_threads(1)
    path, sims, opponent, side, games, seed = job
    rng, engine = np.random.default_rng(seed), Engine(OLD_TRAINING)
    me = Network(path, sims, rng)
    other = Heuristic(seed) if opponent == "heuristic" else Network(opponent, sims, rng) if opponent.endswith(".pt") else OldAgent(opponent, rng)
    from game import HnefataflEnv
    start, scores, plies = HnefataflEnv(rule_config=OLD_TRAINING).reset()[0]["board"].astype(np.int8), [], []
    for _ in range(games):
        board, turn, result = start.copy(), 0, 0
        for ply in range(500):
            if not len(engine.legal(board, turn)):
                result = 2 - turn  # a player who cannot move loses
                break
            # Two random opening moves when both players would otherwise repeat the same game
            action = int(rng.choice(engine.legal(board, turn))) if sims and ply < 2 else (me if turn == side else other).move(engine, board, turn)
            result = engine.play(board, turn, action)
            if result:
                break
            turn = 1 - turn
        scores.append(0.5 if result == 0 else float(result - 1 == side))
        plies.append(ply + 1)
    return side, scores, plies


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--net", nargs="+", required=True, help="name=path")
    parser.add_argument("--against", nargs="+", required=True, help="name=folder, name=folder:iteration, name=path.pt or heuristic")
    parser.add_argument("--sims", type=int, nargs="+", default=[0])
    parser.add_argument("--games", type=int, default=100, help="for each side")
    parser.add_argument("--procs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=70_000)
    parser.add_argument("--out", default=os.path.join(HERE, "versus_old.csv"))
    args = parser.parse_args()
    with Pool(args.procs) as pool:
        for name, path in (x.split("=") for x in args.net):
            for rival, sims in ((r, s) for r in args.against for s in args.sims):
                label, _, where = rival.partition("=")
                chunk = 10
                jobs = [(path, sims, where or label, side, chunk, args.seed + 100 * side + k) for side in (0, 1) for k in range(args.games // chunk)]
                parts = pool.map(play, jobs, chunksize=1)
                a, d = (np.concatenate([s for side, s, _ in parts if side == k]) for k in (0, 1))
                every = np.concatenate([a, d])
                row = dict(zip(FIELDS, [name, sims, label, len(every), round(every.mean(), 3), round(1.96 * every.std(ddof=1) / np.sqrt(len(every)), 3),
                                        round(a.mean(), 3), round(d.mean(), 3), round(10 * (a.mean() + d.mean() - 1), 2), round(np.mean([p for *_, ps in parts for p in ps]))]))
                new_file = not os.path.exists(args.out)
                with open(args.out, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    if new_file:
                        writer.writeheader()
                    writer.writerow(row)
                print("{player} ({sims} sims) against {opponent}: {score} +/- {margin95} (attacking {as_attacker}, defending {as_defender}), reward {reward}, {plies} plies, {games} games".format(**row), flush=True)


if __name__ == "__main__":
    main()
