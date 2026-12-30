"""
Gives a trained network more channels without changing how it plays.

The old weights are copied. A new part may listen to everything, but every weight from a
new part into an old one starts at zero, and the old channels keep their own normalisation
(PartNorm in graph_net.py). So the wider network first gives exactly the same answers, and
training then finds a use for the extra room. (Net2Net, Chen, Goodfellow and Shlens 2015,
is the same idea for networks without a normalisation that mixes the channels.)

    python grow.py --run runs/selfplay_S9 --config experiments/configs/S10.yaml --out runs/selfplay_S10

copies a saved self-play run, its optimiser's averages and recorded positions included, so
that selfplay.py can continue it with the wider network.
"""
import argparse
import os
import shutil

import torch
import yaml

from networks import build_network

EMBEDDINGS = ("body.piece.weight", "body.place.weight")  # indexed by what they describe: a new channel here is not an input


def grow(old, fresh, quiet=0.0):
    """
    The arrays of `fresh` (a wider network's) with those of `old` (the trained one's) put
    inside them. `quiet` fills the weights from new parts into old ones; None leaves them.
    """
    out = {}
    for name, new in fresh.items():
        have, new = old[name].to(new.device), new.clone()
        if have.shape == new.shape:
            out[name] = have.clone()
            continue
        if new.dim() == 1:
            new[:len(have)] = have
        else:
            rows, cols = have.shape
            if name.endswith(".context.0.weight"):  # its inputs: the average square, the king's square (one per channel), the rules
                a, b = have.shape[0], new.shape[0]  # the two widths
                at = [*range(a), *range(b, b + a), *range(2 * b, new.shape[1])]
            else:
                at = list(range(cols))
            if quiet is not None and name not in EMBEDDINGS:
                new[:rows] = quiet
            new[:rows, at] = have
        out[name] = new
    return out


def grow_optimiser(state, old, wide):
    """AdamW's running averages for the wider network; a new weight starts with its array's usual gradient size."""
    names = [name for name, _ in wide.named_parameters()]
    shapes = dict(wide.named_parameters())
    each = {name: state["state"][i] for i, name in enumerate(names)}
    first = grow({n: s["exp_avg"] for n, s in each.items()}, {n: torch.zeros_like(p.data, device="cpu") for n, p in shapes.items()}, None)
    second = grow({n: s["exp_avg_sq"] for n, s in each.items()},
                  {n: torch.full_like(p.data, float(each[n]["exp_avg_sq"].mean()), device="cpu") for n, p in shapes.items()}, None)
    return {"param_groups": state["param_groups"],
            "state": {i: {"step": each[n]["step"], "exp_avg": first[n], "exp_avg_sq": second[n]} for i, n in enumerate(names)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Folder with latest.pt and buffer.npz")
    parser.add_argument("--config", required=True, help="The wider run's settings; network.grown_from is the old width")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if os.path.exists(os.path.join(args.out, "latest.pt")):
        raise SystemExit(f"{args.out} already holds a run")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    saved = torch.load(os.path.join(args.run, "latest.pt"), map_location="cpu", weights_only=False)
    if cfg["network"]["grown_from"] != saved["config"]["network"]["channels"]:
        raise SystemExit("network.grown_from must be the width of the saved network")
    torch.manual_seed(args.seed)
    old, wide = build_network(saved["config"]["network"]), build_network(cfg["network"])
    fresh = wide.state_dict()
    out = {**saved, "config": cfg, "network": grow(saved["network"], fresh), "average": grow(saved["average"], fresh),
           "optimiser": grow_optimiser(saved["optimiser"], old, wide)}
    os.makedirs(args.out, exist_ok=True)
    shutil.copy(os.path.join(args.run, "buffer.npz"), args.out)
    torch.save(out, os.path.join(args.out, "latest.pt"))
    torch.save({"network": out["average"], "config": cfg, "round": saved["round"], "games": saved["games"], "positions": saved["positions"]},
               os.path.join(args.out, f"net_{saved['round']:05d}.pt"))
    count = lambda net: sum(p.numel() for p in net.parameters())
    print(f"{args.out}: round {saved['round']}, {count(old):,} weights grown to {count(wide):,}")


if __name__ == "__main__":
    main()
