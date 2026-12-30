"""
Architecture and size study: which network suits this data?

Trains each candidate network by supervised learning to copy the heuristic player
on the positions recorded by pretrain.py (same data, same number of epochs, same
optimiser for every candidate), then reports on held-out positions:

  agree      how often its top move is the heuristic player's move
  wins       how often it picks a winning move when one is on the board
  value MSE  error of the value head against the training-return target
  train gap  training agreement minus held-out agreement (overfitting)
  params     number of parameters
  CPU ms     time to choose one move on the CPU, which sets the speed of RL games

Results are appended to experiments/arch_study.csv.

Held-out positions come from games of their own. Runs before 22 December (all of
arch_study.csv and arch_study_graph.csv) held out random positions instead, so
their value errors reward recognising a game seen in training.

Networks marked "+ turns" see each training position rotated or reflected at random
(a fair comparison for the symmetric graph network, which has that built in).

    python experiments/arch_study.py --epochs 4
"""
import argparse
import csv
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import train  # noqa: E402
from game import HnefataflEnv  # noqa: E402
from heuristics import winning_moves  # noqa: E402
from pretrain import Packed, split_by_game, value_targets  # noqa: E402

RULES = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}


def spatial(channels, blocks, block="res", rays=False):
    return {"network_architecture": "spatial", "policy_kwargs": {
        "destination_head": True,
        "features_extractor_kwargs": {"channels": channels, "blocks": blocks, "block": block, "rays": rays}}}


def graph(channels, blocks, symmetric):
    return {"network_architecture": "graph", "policy_kwargs": {
        "graph_heads": True,
        "features_extractor_kwargs": {"channels": channels, "blocks": blocks, "symmetric": symmetric}}}


def edge_head(config):
    config["policy_kwargs"].pop("destination_head")
    config["policy_kwargs"]["graph_heads"] = True
    return config


CANDIDATES = {
    "res 32x2": spatial(32, 2),
    "res 48x4 (current)": spatial(48, 4),
    "res 64x6": spatial(64, 6),
    "res 96x8": spatial(96, 8),
    "res 64x6 + rays": spatial(64, 6, rays=True),
    "res 48x4 + rays": spatial(48, 4, rays=True),
    "axial 48x4": spatial(48, 4, block="axial"),
    "axial 48x4 + rays": spatial(48, 4, block="axial", rays=True),
    "axial 64x6 + rays": spatial(64, 6, block="axial", rays=True),
    "transformer 64x4 + rays": {"network_architecture": "transformer", "policy_kwargs": {
        "destination_head": True, "features_extractor_kwargs": {"channels": 64, "blocks": 4, "rays": True}}},
    "res 64x6 + rays + edge head": edge_head(spatial(64, 6, rays=True)),
    "res 64x6 + rays + turns": spatial(64, 6, rays=True),
    "graph 64x6": graph(64, 6, symmetric=False),
    "graph 64x6 symmetric": graph(64, 6, symmetric=True),
    "graph 96x6 symmetric": graph(96, 6, symmetric=True),
}


def build(config):
    return train.HybridMaskablePPO(train.policy_class_for(config), HnefataflEnv(rule_config=RULES), device="cpu",
                                   policy_kwargs=train.build_policy_kwargs(config))


def forward(policy, obs, mask):
    features = policy.extract_features(obs, policy.features_extractor)
    return policy.action_net(features).masked_fill(~mask, -1e9), policy.value_net(features).squeeze(1)


def cpu_ms(model):
    env = HnefataflEnv(rule_config=RULES)
    obs, _ = env.reset()
    mask = env.valid_action_mask()
    torch.set_num_threads(1)
    for _ in range(5):
        model.predict(obs, action_masks=mask)
    started = time.perf_counter()
    for _ in range(50):
        model.predict(obs, action_masks=mask)
    return 1000 * (time.perf_counter() - started) / 50


def main():
    parser = argparse.ArgumentParser(description="Compare network designs by imitation of the heuristic player.")
    parser.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "pretrained", "positions.pkl"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--only", nargs="*", help="Names of candidates to run (default: all)")
    parser.add_argument("--out", default=os.path.join(HERE, "arch_study.csv"))
    args = parser.parse_args()

    with open(args.data, "rb") as f:
        rows = pickle.load(f)
    held_out, train_rows = split_by_game(rows, 5000)
    targets = value_targets(train_rows, 0.995, 3.0)
    held_targets = value_targets(held_out, 0.995, 3.0)

    # Winning moves in the held-out positions, to score tactical accuracy.
    env = HnefataflEnv(rule_config=RULES)
    env.reset()
    wins = []
    for r in held_out:
        env.board[:] = r[0]
        env.current_player = r[1]
        wins.append(set(winning_moves(env)))
    print(f"{sum(bool(w) for w in wins)} of {len(held_out)} held-out positions have a winning move")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    names = args.only or list(CANDIDATES)
    data, held_data = Packed(train_rows, device), Packed(held_out, device)
    targets, held_targets = targets.to(device), held_targets.to(device)
    for name in names:
        torch.manual_seed(0)
        np.random.seed(0)
        model = build(CANDIDATES[name])
        params = sum(p.numel() for p in model.policy.parameters())
        policy = model.policy.to(device)
        optimiser = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
        steps = args.epochs * (len(train_rows) // args.batch)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
        order = np.arange(len(train_rows))
        started = time.time()
        for _ in range(args.epochs):
            np.random.shuffle(order)
            for start in range(0, len(train_rows) - args.batch + 1, args.batch):
                idx = order[start:start + args.batch]
                obs, mask, label = data.batch(idx, turn=name.endswith("turns"))
                logits, values = forward(policy, obs, mask)
                loss = F.cross_entropy(logits, label) + 0.02 * F.mse_loss(values, targets[torch.as_tensor(idx, device=device)])
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimiser.step()
                schedule.step()
        train_seconds = time.time() - started

        def score(source, count, subset_targets, with_wins):
            agree, err, chances, taken = [], [], 0, 0
            with torch.no_grad():
                for i in range(0, count, 500):
                    obs, mask, label = source.batch(np.arange(i, min(i + 500, count)))
                    logits, values = forward(policy, obs, mask)
                    top = logits.argmax(1)
                    agree.append((top == label).float().mean().item())
                    err.append(F.mse_loss(values, subset_targets[i:i + 500]).item())
                    if with_wins:
                        for j, action in enumerate(top.cpu().numpy()):
                            if wins[i + j]:
                                chances += 1
                                taken += int(action in wins[i + j])
            return float(np.mean(agree)), float(np.mean(err)), taken / max(chances, 1)

        agree, mse, win_rate = score(held_data, len(held_out), held_targets, True)
        train_agree = score(data, 5000, targets, False)[0]
        policy.to("cpu")
        row = {"network": name, "params": params, "held_out_agree": round(agree, 3),
               "train_agree": round(train_agree, 3), "train_gap": round(train_agree - agree, 3),
               "wins_taken": round(win_rate, 3), "value_mse": round(mse, 2),
               "cpu_ms_per_move": round(cpu_ms(model), 2), "train_seconds": round(train_seconds),
               "epochs": args.epochs}
        new_file = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print(", ".join(f"{k}={v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
