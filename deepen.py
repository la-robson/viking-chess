"""
Starts a self-play run with a deeper network that plays exactly like an existing one.

    python deepen.py S4 S5            # runs/selfplay_S4 -> runs/selfplay_S5

A layer of the graph network adds something to what it is given, and a new layer adds
nothing until it is trained. So a copy of a network with extra layers at the end gives
the same moves and values as the original, and self-play carries on from there without
starting over. The new run gets the old one's recorded positions and counters, its own
config (experiments/configs/NEW.yaml, which sets the number of layers) and a new optimiser.
"""
import copy
import os
import shutil
import sys

import torch
import yaml

from networks import add_rule_inputs, build_network

HERE = os.path.dirname(os.path.abspath(__file__))


def deepen(weights, old, new):
    """The weights of a network with config `old`, fitted to the deeper config `new`."""
    small, big = ({"blocks": 6, **c} for c in (old, new))
    if big.pop("blocks") < small.pop("blocks") or small != big or old["type"] != "graph" or old.get("pattern"):
        raise ValueError("Only the number of layers of a graph network can change, and only upwards")
    out = build_network(new).state_dict()
    out.update(add_rule_inputs(weights))
    return out


def main():
    source, target = sys.argv[1:]
    was, folder = (os.path.join(HERE, "runs", f"selfplay_{name}") for name in (source, target))
    with open(os.path.join(HERE, "experiments", "configs", f"{target}.yaml")) as f:
        cfg = yaml.safe_load(f)
    if os.path.exists(os.path.join(folder, "latest.pt")):
        sys.exit(f"{folder} already holds a run")
    saved = torch.load(os.path.join(was, "latest.pt"), map_location="cpu", weights_only=False)
    torch.manual_seed(0)
    network = deepen(saved["network"], saved["config"]["network"], cfg["network"])
    average = {name: saved["average"].get(name, w) for name, w in copy.deepcopy(network).items()}
    average.update(add_rule_inputs(saved["average"]))
    # A new optimiser, set up as selfplay.py does. `steps` starts again so that its warm-up does too.
    model = build_network(cfg["network"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    os.makedirs(folder, exist_ok=True)
    shutil.copy2(os.path.join(was, "buffer.npz"), folder)
    torch.save({**saved, "network": network, "average": average, "optimiser": optimiser.state_dict(), "steps": 0, "config": cfg}, os.path.join(folder, "latest.pt"))
    print(f"{folder}: round {saved['round']} of {source}, with {cfg['network']['blocks']} layers")


if __name__ == "__main__":
    main()
