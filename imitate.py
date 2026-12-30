"""
Warm start for selfplay.py: records games between strong hand-written players and
trains a network to choose their moves and predict who wins.

    python imitate.py --config experiments/configs/S1.yaml --games 6000 --data runs/warm/teacher.npz --out runs/warm/S1.pt

The teacher is the phone game's Hard player (the "points" evaluation, two moves
deep). The players in the recorded games make some random moves, so the data covers
bad positions too, but every position is labelled with the teacher's own choice. The
games follow the config's rule_mix, so the network starts with every rule set in it.
"""
import argparse
import json
import os
import random
import time
from multiprocessing import Pool

import numpy as np
import torch
import yaml

from fast_engine import Engine, SearchAgent
from selfplay import Buffer, Table, losses
from networks import build_network, widen_rules
from graph_net import symmetries
from rules import RULE_SETS, random_rules


def record(job):
    name, games, seed, depth, max_plies = job
    rng, out, table = random.Random(seed), [], Table(1, max_plies)
    generator = np.random.default_rng(seed)
    for k in range(games):
        rules = RULE_SETS[name] if name != "random" else random_rules(generator)
        engine, teacher = Engine(rules), SearchAgent(rules, depth=depth, evaluation="points", seed=seed * 1000 + k)
        table.reset(0, name, engine)
        slips, rows, result = [rng.choice((0.0, 0.05, 0.15, 0.3)) for _ in range(2)], [], 0
        while not result:
            board, player = table.boards[0], int(table.players[0])
            if len(engine.legal(board, player)) == 0:
                result = table.play(0, 0)  # no legal move: whatever is played loses
                break
            action = teacher.move(board, player, table.twice[0] if player == 1 else ())
            rows.append((board.copy(), player, action))
            if rng.random() < slips[player]:
                action = int(rng.choice(engine.legal(board, player)))
            result = table.play(0, action)
        score = {1: 1.0, 2: -1.0, 3: 0.0}[result]
        out.append((np.stack([r[0] for r in rows]), np.array([r[1] for r in rows], np.int8), np.array([r[2] for r in rows], np.int32),
                    np.tile(engine.rules.row().astype(np.int8), (len(rows), 1)), score, name))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--games", type=int, default=6000)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--procs", type=int, default=6)
    parser.add_argument("--data", default=None, help="Recorded games (.npz): reused if the file exists, written if not")
    parser.add_argument("--epochs", type=float, default=6)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.data and os.path.exists(args.data):
        with np.load(args.data) as d:
            boards, players, actions, rules, scores, game = (d[k] for k in ("boards", "players", "actions", "rules", "scores", "game"))
    else:
        started, per_job, total = time.time(), 10, sum(cfg["rule_mix"].values())
        names = [name for name, share in cfg["rule_mix"].items() for _ in range(round(args.games * share / total / per_job))]
        random.Random(0).shuffle(names)
        jobs = [(name, per_job, 7919 * i + 13, args.depth, cfg["max_plies"]) for i, name in enumerate(names)]
        with Pool(args.procs) as pool:
            recorded = [g for part in pool.imap_unordered(record, jobs) for g in part]
        boards, players, actions, rules = (np.concatenate([g[k] for g in recorded]) for k in range(4))
        game = np.concatenate([np.full(len(g[0]), i) for i, g in enumerate(recorded)])
        scores = np.array([g[4] for g in recorded], np.float32)
        print(f"{len(recorded)} games, {len(boards)} positions in {time.time() - started:.0f}s", flush=True)
        for name in cfg["rule_mix"]:
            r = [g for g in recorded if g[5] == name]
            print(f"  {name}: {len(r)} games, attacker won {np.mean([g[4] == 1 for g in r]):.0%}, drawn {np.mean([g[4] == 0 for g in r]):.0%}, "
                  f"defender won {np.mean([g[4] == -1 for g in r]):.0%}, {np.mean([len(g[0]) for g in r]):.0f} moves", flush=True)
        if args.data:
            os.makedirs(os.path.dirname(args.data), exist_ok=True)
            np.savez_compressed(args.data, boards=boards, players=players, actions=actions, rules=rules, scores=scores, game=game)

    held = game < 100  # whole games, so none is in both sets
    sets = []
    for chosen in (~held, held):
        b = Buffer(int(chosen.sum()))
        b.n = b.size
        b.board[:], b.player[:], b.rules[:] = boards[chosen], players[chosen], widen_rules(rules[chosen])
        b.actions[:, 0], b.probs[:, 0] = actions[chosen], 1.0
        b.result[:] = scores[game[chosen]] * np.where(players[chosen] == 0, 1, -1)
        b.root[:] = b.result
        sets.append(b)
    data, held_out = sets
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    network = build_network(cfg["network"]).to(device)
    turns = None if cfg["network"].get("symmetric", True) and cfg["network"]["type"] == "graph" else symmetries()
    steps = int(args.epochs * data.n / args.batch)
    optimiser = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=steps, pct_start=0.1)
    started, report = time.time(), max(1, steps // 10)
    for step in range(steps):
        policy, _, value, _, _ = losses(network, data, np.random.randint(data.n, size=args.batch), device, turns)
        optimiser.zero_grad()
        (policy + cfg["value_weight"] * value).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        if (step + 1) % report == 0 or step + 1 == steps:
            network.eval()
            with torch.no_grad():
                parts = [losses(network, held_out, np.arange(i, min(i + 512, held_out.n)), device, None) for i in range(0, held_out.n, 512)]
            network.train()
            means = torch.stack([torch.stack(p) for p in parts]).mean(dim=0).cpu().tolist()
            print(json.dumps({"step": step + 1, "of": steps, "policy_loss": round(means[0], 3), "value_mse": round(means[2], 3),
                              "copies_teacher": round(means[4], 3), "seconds": round(time.time() - started)}), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"network": network.state_dict(), "config": cfg, "round": 0, "games": 0}, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
