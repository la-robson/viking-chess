"""
Networks for self-play (selfplay.py): board and player in, move scores and a value out.

    network(boards, players, rules) -> logits (batch, 14641), values in [-1, 1] (batch,)

boards are (batch, 121) integers, players (batch,) with 0 for the attacker, rules
(batch, 16) numbers from fast_engine.Rules.vector() (only read by networks with
rule_inputs, which can play many rule sets). The
bodies are the ones train.py uses, so the architecture study applies to both.
"""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from fast_engine import Rules
from graph_net import RULE_INPUTS, EdgeHead, HnefataflGraph, OrbitValueHead

SPACE = gym.spaces.Dict({"board": gym.spaces.Box(0, 3, (11, 11), np.int8), "current_player": gym.spaces.Discrete(2)})


class PlayNetwork(nn.Module):
    def __init__(self, body, policy, value):
        super().__init__()
        self.body, self.policy, self.value = body, policy, value

    def forward(self, boards, players, rules=None):
        features = self.body({"board": boards.reshape(-1, 11, 11), "rules": rules,
                              "current_player": nn.functional.one_hot(players.long(), 2).float()})
        return self.policy(features), torch.tanh(self.value(features).squeeze(1))


def build_network(config):
    config = dict(config)
    kind = config.pop("type")
    if kind == "graph":
        body = HnefataflGraph(SPACE, **config)
        return PlayNetwork(body, EdgeHead(body.channels), OrbitValueHead(body.channels, body.orbit))
    if kind == "res":
        from train import HnefataflPlanes, SpatialValueHead
        config.pop("symmetric", None)
        body = HnefataflPlanes(SPACE, **config)
        return PlayNetwork(body, EdgeHead(body.channels), SpatialValueHead(body.channels))
    raise ValueError(f"Unknown network type {kind!r}")


def add_rule_inputs(weights):
    """
    Fits the weights of a graph network saved when there were fewer rules: it ignores
    each new rule (weight 0) until it is trained further. Rules come last in every input.
    """
    out = dict(weights)
    missing = RULE_INPUTS - weights["body.rules.weight"].shape[1] if "body.rules.weight" in weights else 0
    for name, w in weights.items():
        if missing and (name == "body.rules.weight" or name.endswith(".context.0.weight")):
            out[name] = torch.nn.functional.pad(w, (0, missing))
    return out


def widen_rules(rows):
    """The same for recorded rows of Rules: games recorded before a rule existed did not use it."""
    return np.pad(rows, ((0, 0), (0, len(Rules._fields_) - rows.shape[1])))


def load_network(path, device="cpu"):
    """A network saved by selfplay.py or imitate.py, with its config."""
    saved = torch.load(path, map_location=device, weights_only=False)
    config = saved["config"]
    if config["network"].get("rule_inputs"):  # saved before the newest rules were added
        config["network"]["rule_inputs"] = RULE_INPUTS
    network = build_network(config["network"]).to(device)
    network.load_state_dict(add_rule_inputs(saved["network"]))
    return network.eval(), config
