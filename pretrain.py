"""
Warm start: teach a policy to copy the heuristic player before reinforcement learning.

Self-play PPO from a random network has to discover even one-move wins by chance.
This script records games between heuristic players (scripted.HeuristicAgent, with
some random moves mixed in for variety), then trains the spatial network by
supervised learning:

  * the policy head to predict the noise-free heuristic move in each position
    (cross-entropy over the legal moves);
  * the value head to predict the return the learner would see in training: the
    end-of-game reward (+10 / -10 / 0) discounted by the learner's remaining
    moves, minus weight * Phi(position) when potential-based shaping is on
    (with that shaping, the shaped value of a position is its plain value minus
    the shaping weight times its potential).

The same weights are saved as both an attacker and a defender model, ready for
train.py to resume from (resume_attacker_model / resume_defender_model).

DAgger (--student): games are played by an already-trained network instead (each
side is the network three times in four, otherwise a noisy heuristic player), and
every position it reaches is still labelled with the heuristic player's move. This
teaches the network what to do in the positions its own mistakes lead to, which
heuristic-vs-heuristic games never visit. Combine with the earlier positions:

    python pretrain.py --config experiments/configs/H9_dagger.yaml --student pretrained_h8/bc_ \
        --data pretrained/positions.pkl --games 3000 --out pretrained_h9

    python pretrain.py --config experiments/configs/H5_warm_start.yaml --games 2400 --out pretrained
"""
import argparse
import os
import pickle
import random
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from game import HnefataflEnv
from graph_net import symmetries
from heuristics import potential_for

NOISE_LEVELS = (0.0, 0.1, 0.3, 0.5)


def record_games(job):
    """
    Plays `games` games and returns one row per position, labelled with the
    heuristic player's move. Players are noisy heuristic players, or with a
    `student` model prefix, mostly that network (DAgger).
    """
    from scripted import heuristic_player

    seed, games, rule_config, student = job
    random.seed(seed)
    np.random.seed(seed)
    teacher = heuristic_player(rule_config)
    env = HnefataflEnv(rule_config=rule_config)
    networks = None
    if student:
        from sb3_contrib import MaskablePPO
        torch.set_num_threads(1)
        networks = [MaskablePPO.load(student + side, device="cpu") for side in ("attacker", "defender")]
    rows = []
    for _ in range(games):
        players = [heuristic_player(rule_config, epsilon=random.choice(NOISE_LEVELS)) for _ in range(2)]
        if networks:
            players = [networks[side] if random.random() < 0.75 else players[side] for side in (0, 1)]
        obs, _ = env.reset()
        game_rows, done, info = [], False, {}
        while not done:
            mask = env.valid_action_mask()
            label, _ = teacher.predict(obs, mask)
            player = int(obs["current_player"])
            game_rows.append([obs["board"].copy(), player, np.where(mask)[0].astype(np.int16), int(label),
                              potential_for(env.board, player)])
            action, _ = players[player].predict(obs, action_masks=mask)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        winner = 0 if info.get("is_attacker_win") else 1 if info.get("is_defender_win") else None
        # Each side's own moves still to come, counting this one: the learner's steps to the end.
        remaining = {0: 0, 1: 0}
        for row in reversed(game_rows):
            side = row[1]
            remaining[side] += 1
            outcome = 0.0 if winner is None else (10.0 if winner == side else -10.0)
            row.extend([outcome, remaining[side]])
        rows.extend(game_rows)
    return rows


def generate(games, procs, rule_config, seed=0, student=None):
    per_job = max(1, games // (procs * 4))
    jobs = [(seed + i, per_job, rule_config, student) for i in range(max(1, games // per_job))]
    with Pool(procs) as pool:
        parts = pool.map(record_games, jobs)
    return [row for part in parts for row in part]


class Packed:
    """All rows as arrays on the device, so batches cost nothing to assemble."""

    def __init__(self, rows, device):
        self.boards = torch.tensor(np.stack([r[0] for r in rows]).reshape(-1, 121), device=device)
        self.players = torch.tensor([r[1] for r in rows], device=device)
        self.labels = torch.tensor([r[3] for r in rows], device=device)
        legal = np.full((len(rows), max(len(r[2]) for r in rows)), 14641, dtype=np.int32)
        for i, r in enumerate(rows):
            legal[i, :len(r[2])] = r[2]
        self.legal = torch.tensor(legal, device=device)
        self.turns = torch.tensor(symmetries(), device=device)
        self.device = device

    def batch(self, idx, turn=False):
        idx = torch.as_tensor(idx, device=self.device)
        boards, legal, labels = self.boards[idx], self.legal[idx].long(), self.labels[idx]
        if turn:
            perm = self.turns[torch.randint(8, (len(idx),), device=self.device)]
            boards = torch.zeros_like(boards).scatter(1, perm, boards)
            move = lambda a: perm.gather(1, a // 121) * 121 + perm.gather(1, a % 121)
            padding = legal == 14641
            legal = move(legal.masked_fill(padding, 0)).masked_fill(padding, 14641)
            labels = move(labels[:, None]).squeeze(1)
        mask = torch.zeros(len(idx), 14642, dtype=torch.bool, device=self.device).scatter_(1, legal, True)[:, :14641]
        return {"board": boards.reshape(-1, 11, 11).float(), "current_player": self.players[idx]}, mask, labels


def split_by_game(rows, held, seed=0):
    """
    Shuffled (held-out, training) rows, with no game in both: neighbouring positions
    share an outcome, so a random split lets a network score well on held-out values
    by recognising games. `rows` must be in the order they were recorded.
    """
    board, first = HnefataflEnv(), rows[0][0]
    board.reset()
    starts = [i for i, r in enumerate(rows) if r[1] == 0 and np.array_equal(r[0], board.board)]
    assert np.array_equal(first, board.board), "rows must begin with the start of a game"
    games = [rows[a:b] for a, b in zip(starts, starts[1:] + [len(rows)])]
    shuffler = random.Random(seed)
    shuffler.shuffle(games)
    out, k = [], 0
    while len(out) < held:
        out += games[k]
        k += 1
    rest = [r for g in games[k:] for r in g]
    shuffler.shuffle(out)
    shuffler.shuffle(rest)
    return out[:held], rest


def value_targets(rows, gamma, weight):
    # Return seen by the learner: the result arrives after `remaining` of its own steps.
    returns = np.array([r[5] * gamma ** (r[6] - 1) for r in rows], dtype=np.float32)
    potentials = np.array([r[4] for r in rows], dtype=np.float32)
    return torch.tensor(returns - weight * potentials)


def main():
    import train  # imported here so worker processes do not load torch models twice

    parser = argparse.ArgumentParser(description="Warm-start the policy by copying the heuristic player.")
    parser.add_argument("--config", required=True, help="Training config: network, rules, PPO and shaping settings")
    parser.add_argument("--games", type=int, default=2400)
    parser.add_argument("--procs", type=int, default=5)
    parser.add_argument("--data", nargs="*", default=None,
                        help="Reuse recorded positions from these pickles (with --student, added to the new games)")
    parser.add_argument("--student", default=None,
                        help="DAgger: model prefix (e.g. pretrained_h8/bc_) whose games to record and label")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--turns", action="store_true", help="Rotate or reflect every training position at random")
    parser.add_argument("--out", default="pretrained")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    rule_config = config.get("rule_config", {})
    gamma = float(config.get("ppo_hyperparams", {}).get("gamma", 0.99))
    weight = float((config.get("reward_shaping") or {}).get("weight", 0.0))
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for path in args.data or []:
        with open(path, "rb") as f:
            rows.extend(pickle.load(f))
    if args.student or not args.data:
        started = time.time()
        new_rows = generate(args.games, args.procs, rule_config, seed=1000 if args.student else 0, student=args.student)
        name = "positions_dagger.pkl" if args.student else "positions.pkl"
        with open(os.path.join(args.out, name), "wb") as f:
            pickle.dump(new_rows, f)
        print(f"Recorded {len(new_rows)} positions in {time.time() - started:.0f}s")
        rows.extend(new_rows)

    held_out, rows = split_by_game(rows, min(5000, len(rows) // 10))
    targets = value_targets(rows, gamma, weight)
    held_targets = value_targets(held_out, gamma, weight)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = train.HybridMaskablePPO(
        train.policy_class_for(config), HnefataflEnv(rule_config=rule_config), device="cpu",
        policy_kwargs=train.build_policy_kwargs(config), **config.get("ppo_hyperparams", {}),
    )
    policy = model.policy.to(device)
    data, held_data = Packed(rows, device), Packed(held_out, device)
    targets, held_targets = targets.to(device), held_targets.to(device)
    optimiser = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(rows) // args.batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)

    def forward(obs, mask):
        features = policy.extract_features(obs, policy.features_extractor)
        logits = policy.action_net(features).masked_fill(~mask, -1e9)
        return logits, policy.value_net(features).squeeze(1)

    def evaluate():
        agree, value_err = [], []
        with torch.no_grad():
            for i in range(0, len(held_out), 500):
                obs, mask, label = held_data.batch(np.arange(i, min(i + 500, len(held_out))))
                logits, values = forward(obs, mask)
                agree.append((logits.argmax(1) == label).float().mean().item())
                value_err.append(F.mse_loss(values, held_targets[i:i + 500]).item())
        return np.mean(agree), np.mean(value_err)

    print(f"Training on {len(rows)} positions for {steps} steps on {device}")
    started = time.time()
    order = np.arange(len(rows))
    step = 0
    for epoch in range(args.epochs):
        np.random.shuffle(order)
        for start in range(0, len(rows) - args.batch + 1, args.batch):
            idx = order[start:start + args.batch]
            obs, mask, label = data.batch(idx, turn=args.turns)
            logits, values = forward(obs, mask)
            policy_loss = F.cross_entropy(logits, label)
            value_loss = F.mse_loss(values, targets[torch.as_tensor(idx, device=device)])
            loss = policy_loss + 0.02 * value_loss
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            step += 1
        agree, value_err = evaluate()
        print(f"epoch {epoch + 1}: policy loss {policy_loss.item():.3f}, held-out agreement {agree:.3f}, "
              f"value MSE {value_err:.2f} ({time.time() - started:.0f}s)", flush=True)

    policy.to("cpu")
    model.policy = policy
    for side in ("attacker", "defender"):
        model.save(os.path.join(args.out, f"bc_{side}"))
    print(f"Saved {args.out}/bc_attacker.zip and {args.out}/bc_defender.zip")


if __name__ == "__main__":
    main()
