"""
Writes saved versions of the self-play network for the phone page:

    python phone/export_models.py                       # the versions in VERSIONS
    python phone/export_models.py S2@90 S2@120          # these ones instead

Each version becomes one small script, phone/models/<run>_<round>.js, that holds its
weights as 16-bit numbers in base64. The page loads only the one that is chosen, by
adding a script tag, which works wherever the page itself does. phone/models/index.js
lists the versions, and the page offers whatever is listed there. phone/net.js reads
the files; test_phone_net.py checks that it plays as the original does.
"""
import base64
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from fast_net import supported  # noqa: E402
from networks import load_network  # noqa: E402
from play import self_play_versions  # noqa: E402

FOLDER = os.path.join(HERE, "models")
VERSIONS = ("S1@0", "S1@5", "S1@10", "S1@20", "S2@30", "S2@40", "S2@60", "S2@80", "S2@100", "S2@120", "S2@140", "S4@155", "S4@225", "S4@290", "S4@355", "S9@490", "S9@695")  # S1@0 copied the hand-written player, before any self-play


def weights(network):
    """Every array of the network, in the order the Network class of net.js takes them."""
    body, policy, value = network.body, network.policy, network.value
    linear = lambda layer: (layer.weight, layer.bias)
    out = [body.piece.weight, body.place.weight, body.rules.weight, body.goal, body.special, *linear(body.norm)]
    for layer in body.layers:
        out += [*linear(layer.norm), layer.message.weight, *linear(layer.axis), *linear(layer.own), *linear(layer.out),
                *linear(layer.context[0]), *linear(layer.context[2])]
    out += [*linear(policy.start), *linear(policy.land), *linear(policy.start_bias), *linear(policy.land_bias), policy.distance]
    out += [*linear(value.squeeze), *linear(value.net[0]), *linear(value.net[2])]
    return np.concatenate([w.detach().cpu().float().numpy().reshape(-1) for w in out])


def pack(name, network, config, kind="float16"):
    """A network as the object that TaflNet.decode() reads."""
    body, policy, value = network.body, network.policy, network.value
    if not supported(network) or not body.rule_inputs or body.layers[0].context is None:
        raise ValueError("net.js only runs symmetric graph networks with context and rule inputs, and without attention layers")
    numbers = weights(network)
    if not np.abs(numbers).max() < np.finfo(kind).max:
        raise ValueError(f"The weights of {name} do not fit in {kind}")
    return {
        "name": name,
        "shape": {"channels": body.channels, "message": body.layers[0].message.out_features, "layers": len(body.layers),
                  "dim": policy.start.out_features, "squeeze": value.squeeze.out_features, "hidden": value.net[0].out_features},
        "cScale": config.get("c_scale", 0.25),
        "format": kind,
        "data": base64.b64encode(numbers.astype("<f2" if kind == "float16" else "<f4").tobytes()).decode(),
    }


def main():
    found = {version.id: version for version in self_play_versions(os.path.dirname(HERE))}
    chosen = sys.argv[1:] or VERSIONS
    if missing := [name for name in chosen if name not in found]:
        print(f"Not found: {', '.join(missing)}. The saved versions are: {', '.join(found)}")
        return 1
    os.makedirs(FOLDER, exist_ok=True)
    listed = []
    for version in sorted((found[name] for name in dict.fromkeys(chosen)), key=lambda v: (v.round, v.run)):
        network, config = load_network(version.path)
        file = f"{version.run}_{version.round}.js"
        with open(os.path.join(FOLDER, file), "w", encoding="utf-8") as f:
            f.write(f"/* The self-play network {version.id}, written by export_models.py for net.js. */\n"
                    f'(self.TaflModels = self.TaflModels || {{}})["{version.id}"] = {json.dumps(pack(version.id, network, config))};\n')
        listed.append({"id": version.id, "run": version.run, "round": version.round, "file": file})
        print(f"{version.id:7} {file:12} {os.path.getsize(os.path.join(FOLDER, file)) / 1000:.0f} kB")
    with open(os.path.join(FOLDER, "index.js"), "w", encoding="utf-8") as f:
        f.write("/* The versions of the self-play network in this folder, oldest first. Written by export_models.py. */\n"
                f"self.TaflVersions = {json.dumps(listed, indent=1)};\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
