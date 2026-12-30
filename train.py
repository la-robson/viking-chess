import os
import gc
import copy
import time
import yaml
import argparse
from datetime import datetime
from functools import partial
import gymnasium as gym
from game import HnefataflEnv
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from mcts import MCTS
from scripted import ScriptedAgent, heuristic_player
from heuristics import potential_for
from graph_net import EdgeHead, HnefataflGraph, OrbitValueHead

def make_env(playing_as, agent_name, opponent_pool, opponent_prefix, use_elo_ranking, rule_config=None, opponent_mcts_sims=0, shaping=None):
    def _init():
        base_env = HnefataflEnv(rule_config=rule_config)
        env = OpponentWrapper(base_env, playing_as=playing_as, agent_name=agent_name, opponent_pool=opponent_pool, opponent_prefix=opponent_prefix, use_elo_ranking=use_elo_ranking, opponent_mcts_sims=opponent_mcts_sims, shaping=shaping)
        env = ActionMasker(env, mask_fn)
        info_keys = ("is_attacker_win", "is_defender_win", "is_draw", "attacker_pieces_lost_pct", "defender_pieces_lost_pct", "opponent_elo", "agent_elo")
        env = Monitor(env, info_keywords=info_keys)
        return env
    return _init

def mask_fn(env: gym.Env) -> np.ndarray:
    # We must use .unwrapped to bypass the OpponentWrapper and reach the base class
    return env.unwrapped.valid_action_mask()

class HnefataflCNN(BaseFeaturesExtractor):
    """
    Custom CNN feature extractor for the Hnefatafl Dict observation space.
    """
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 512):
        # We call the parent constructor and tell it the size of our output vector
        super().__init__(observation_space, features_dim)

        # 1. The Convolutional Layers for the 11x11 board
        # We treat the board as an image with 1 colour channel.
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Flatten()
        )

        # To find out how many numbers the CNN outputs, we pass a dummy tensor through it
        with torch.no_grad():
            dummy_board = torch.zeros(1, 1, 11, 11) # [batch_size, channels, height, width]
            n_flatten = self.cnn(dummy_board).shape[1]

        # 2. The Linear Combiner
        # We take the flattened CNN output + 1 (for the current_player flag) 
        # and compress it down to our target features_dim.
        self.linear = nn.Sequential(
            nn.Linear(n_flatten + 2, features_dim),
            nn.ReLU()
        )

    def forward(self, observations) -> torch.Tensor:
        # The base environment passes the board as [batch_size, 11, 11]
        board = observations["board"].float()
        
        # PyTorch Conv2d requires a channel dimension: [batch_size, channels, H, W]
        if len(board.shape) == 3:
            board = board.unsqueeze(1) 
            
        # Pass board through CNN
        cnn_features = self.cnn(board)
        player_flag = observations["current_player"].float()
        player_flag = torch.flatten(player_flag, start_dim=1)

        # Concatenate the visual features with the player flag
        combined_features = torch.cat([cnn_features, player_flag], dim=1)

        # Pass through the final linear layer
        return self.linear(combined_features)

class HnefataflMLP(BaseFeaturesExtractor):
    """
    Custom MLP feature extractor for the Hnefatafl Dict observation space.
    """
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        
        # Board is 11x11 = 121
        n_flatten = 11 * 11
        
        # SB3 one-hot encodes Discrete(2) into a vector of length 2
        self.linear = nn.Sequential(
            nn.Linear(n_flatten + 2, features_dim),
            nn.ReLU()
        )

    def forward(self, observations) -> torch.Tensor:
        board = observations["board"].float()
        board = torch.flatten(board, start_dim=1)
        
        player_flag = observations["current_player"].float()
        player_flag = torch.flatten(player_flag, start_dim=1)
        
        combined_features = torch.cat([board, player_flag], dim=1)
        
        return self.linear(combined_features)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class HnefataflResNet(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 512, num_blocks: int = 4, num_channels: int = 32):
        super().__init__(observation_space, features_dim)
        self.conv_initial = nn.Sequential(
            nn.Conv2d(1, num_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(num_channels),
            nn.ReLU()
        )
        
        self.res_blocks = nn.Sequential(
            *[ResBlock(num_channels) for _ in range(num_blocks)]
        )
        
        self.conv_final = nn.Sequential(
            nn.Conv2d(num_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        with torch.no_grad():
            dummy_board = torch.zeros(1, 1, 11, 11)
            n_flatten = self.conv_final(self.res_blocks(self.conv_initial(dummy_board))).shape[1]
            
        self.linear = nn.Sequential(
            nn.Linear(n_flatten + 2, features_dim),
            nn.ReLU()
        )

    def forward(self, observations) -> torch.Tensor:
        board = observations["board"].float()
        if len(board.shape) == 3:
            board = board.unsqueeze(1)
        
        x = self.conv_initial(board)
        x = self.res_blocks(x)
        cnn_features = self.conv_final(x)
        
        player_flag = observations["current_player"].float()
        player_flag = torch.flatten(player_flag, start_dim=1)
        
        combined_features = torch.cat([cnn_features, player_flag], dim=1)
        return self.linear(combined_features)


class PlainResBlock(nn.Module):
    """Residual block without normalisation layers."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv2(self.relu(self.conv1(x)))
        return self.relu(out + x)


def ray_planes(board):
    """
    Topology-aware input planes for a batch of boards (batch, 11, 11) of piece
    codes. Pieces move like rooks, so what matters about a square is what lies at
    the end of each of its four lines. For every square and direction this gives:
    one-hot of the first thing met (attacker, defender, king, empty corner or
    throne, board edge: 5 planes) and the distance to it divided by 10 (1 plane;
    the edge just past the last square is at distance 11).
    4 directions x 6 = 24 planes.
    """
    batch = board.shape[0]
    restricted = torch.zeros(11, 11, device=board.device)
    for r, c in [(0, 0), (0, 10), (10, 0), (10, 10), (5, 5)]:
        restricted[r, c] = 1.0
    # Code each square: 0 empty, 1 attacker, 2 defender, 3 king, 4 empty restricted; pad with 5 (edge).
    codes = board.long().clone()
    codes[(codes == 0) & (restricted.bool().unsqueeze(0))] = 4
    padded = torch.full((batch, 11 + 22, 11 + 22), 5, dtype=torch.long, device=board.device)
    padded[:, 11:22, 11:22] = codes
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        found = torch.zeros(batch, 11, 11, dtype=torch.long, device=board.device)
        distance = torch.zeros(batch, 11, 11, device=board.device)
        done = torch.zeros(batch, 11, 11, dtype=torch.bool, device=board.device)
        for k in range(1, 12):
            r0, c0 = 11 + dr * k, 11 + dc * k
            seen = padded[:, r0:r0 + 11, c0:c0 + 11]
            hit = (seen != 0) & ~done
            found = torch.where(hit, seen, found)
            distance = torch.where(hit, torch.full_like(distance, k / 10.0), distance)
            done = done | hit
        one_hot = torch.stack([(found == code).float() for code in (1, 2, 3, 4, 5)], dim=1)
        out.append(torch.cat([one_hot, distance.unsqueeze(1)], dim=1))
    return torch.cat(out, dim=1)


class AxialResBlock(nn.Module):
    """
    Residual block that sees whole rows and columns at once. Besides a 3x3
    convolution it mixes each channel along its row and along its column with
    learned 11x11 weights (one set per channel), so a square learns about pieces
    anywhere on its lines in one layer, as a sliding piece would.
    """
    def __init__(self, channels, size=11):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.row_mix = nn.Parameter(torch.randn(channels, size, size) / size)
        self.col_mix = nn.Parameter(torch.randn(channels, size, size) / size)
        self.out = nn.Conv2d(channels, channels, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        rows = torch.einsum("bchw,cwv->bchv", x, self.row_mix)
        cols = torch.einsum("bchw,chv->bcvw", x, self.col_mix)
        return self.relu(x + self.out(self.relu(self.conv(x) + rows + cols)))


class HnefataflPlanes(BaseFeaturesExtractor):
    """
    Feature extractor for the "spatial" architecture.

    The board is turned into eight 11x11 planes instead of one channel of piece
    codes: attackers, defenders, king, "attacker to move", "defender to move",
    corner squares, the throne, and a plane of ones (so the network can tell the
    board edge from the zero padding). A residual conv tower follows. The output
    keeps the board layout: it is the flattened (channels, 11, 11) feature map,
    which SpatialActionHead reads square by square.

    There are no BatchNorm layers: PPO collects data in eval mode and trains in
    train mode, and BatchNorm makes the network behave differently in the two.
    """
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 0, channels: int = 48, blocks: int = 4,
                 block: str = "res", rays: bool = False):
        super().__init__(observation_space, channels * 11 * 11)
        self.channels = channels
        self.rays = rays

        static = torch.zeros(3, 11, 11)
        for r, c in [(0, 0), (0, 10), (10, 0), (10, 10)]:
            static[0, r, c] = 1.0
        static[1, 5, 5] = 1.0
        static[2] = 1.0
        self.register_buffer("static_planes", static)

        in_planes = 8 + (24 if rays else 0)
        self.stem = nn.Sequential(nn.Conv2d(in_planes, channels, kernel_size=3, padding=1), nn.ReLU())
        block_class = {"res": PlainResBlock, "axial": AxialResBlock}[block]
        self.tower = nn.Sequential(*[block_class(channels) for _ in range(blocks)])

    def planes(self, observations) -> torch.Tensor:
        board = observations["board"].float().reshape(-1, 11, 11)
        pieces = torch.stack([(board == value).float() for value in (1, 2, 3)], dim=1)
        # SB3 one-hot encodes Discrete(2), so this is (batch, 2)
        player = torch.flatten(observations["current_player"].float(), start_dim=1)
        player = player[:, :, None, None].expand(-1, 2, 11, 11)
        static = self.static_planes.unsqueeze(0).expand(board.shape[0], -1, -1, -1)
        planes = [pieces, player, static]
        if self.rays:
            planes.append(ray_planes(board))
        return torch.cat(planes, dim=1)

    def forward(self, observations) -> torch.Tensor:
        x = self.tower(self.stem(self.planes(observations)))
        return torch.flatten(x, start_dim=1)


def build_destination_index(size=11):
    """
    Like build_move_index, but indexes the flattened (40, size, size) planes at the
    move's destination square instead of its start square.
    """
    n_actions = size ** 4
    index = torch.zeros(n_actions, dtype=torch.long)
    for r1 in range(size):
        for c1 in range(size):
            for r2 in range(size):
                for c2 in range(size):
                    if (r1 == r2) == (c1 == c2):
                        continue
                    if r1 == r2:
                        direction, distance = (0 if c2 > c1 else 1), abs(c2 - c1)
                    else:
                        direction, distance = (2 if r2 > r1 else 3), abs(r2 - r1)
                    plane = direction * (size - 1) + (distance - 1)
                    index[r1 * size**3 + c1 * size**2 + r2 * size + c2] = plane * size * size + r2 * size + c2
    return index


def build_move_index(size=11):
    """
    Maps the flat action space onto move planes.

    Every legal move is a slide from one square along a row or column, so it can be
    named by (direction, distance, start square): 4 directions x (size - 1)
    distances = 40 planes of size x size. Returns, for each of the size**4 flat
    actions, its index into the flattened (40, size, size) planes, and whether the
    action is a straight slide at all (the others can never be legal).
    """
    n_actions = size ** 4
    index = torch.zeros(n_actions, dtype=torch.long)
    valid = torch.zeros(n_actions, dtype=torch.bool)
    for r1 in range(size):
        for c1 in range(size):
            for r2 in range(size):
                for c2 in range(size):
                    if (r1 == r2) == (c1 == c2):
                        continue  # not a slide along exactly one axis
                    if r1 == r2:
                        direction, distance = (0 if c2 > c1 else 1), abs(c2 - c1)
                    else:
                        direction, distance = (2 if r2 > r1 else 3), abs(r2 - r1)
                    plane = direction * (size - 1) + (distance - 1)
                    action = r1 * size**3 + c1 * size**2 + r2 * size + c2
                    index[action] = plane * size * size + r1 * size + c1
                    valid[action] = True
    return index, valid


class SpatialActionHead(nn.Module):
    """
    Policy head for the "spatial" architecture. A 1x1 convolution turns the feature
    map into 40 move planes (see build_move_index), which are rearranged into the
    14641 flat action logits. A move's logit is computed from the features at its
    start square, with weights shared across the board, so "slide next to the king"
    is learned once rather than separately for every square.
    """
    def __init__(self, channels, size=11, use_destination=False):
        super().__init__()
        self.channels, self.size = channels, size
        self.conv = nn.Conv2d(channels, 4 * (size - 1), kernel_size=1)
        # Small initial weights: the first policy is close to uniform over legal moves.
        nn.init.orthogonal_(self.conv.weight, gain=0.01)
        nn.init.zeros_(self.conv.bias)
        index, valid = build_move_index(size)
        self.register_buffer("move_index", index)
        self.register_buffer("move_valid", valid)
        # With use_destination, a second set of move planes is read at the square the
        # move lands on and added to the first. What matters about a move (landing
        # next to the king, closing a line to a corner, completing a capture) is
        # mostly visible around its destination, which can be up to ten squares from
        # its start: too far for the start square's features to see reliably.
        self.use_destination = use_destination
        if use_destination:
            self.dest_conv = nn.Conv2d(channels, 4 * (size - 1), kernel_size=1)
            nn.init.orthogonal_(self.dest_conv.weight, gain=0.01)
            nn.init.zeros_(self.dest_conv.bias)
            self.register_buffer("dest_index", build_destination_index(size))

    def forward(self, latent_pi):
        x = latent_pi.reshape(-1, self.channels, self.size, self.size)
        planes = torch.flatten(self.conv(x), start_dim=1)
        logits = planes[:, self.move_index]
        if self.use_destination:
            logits = logits + torch.flatten(self.dest_conv(x), start_dim=1)[:, self.dest_index]
        return logits.masked_fill(~self.move_valid, -1e8)


class SpatialValueHead(nn.Module):
    """
    Value head for the "spatial" architecture: a 1x1 convolution squeezes the
    feature map to a few channels before the fully connected layers, which keeps
    the network (and its checkpoints) small.
    """
    def __init__(self, channels, size=11, squeeze=4, hidden=128):
        super().__init__()
        self.channels, self.size = channels, size
        self.net = nn.Sequential(
            nn.Conv2d(channels, squeeze, kernel_size=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(squeeze * size * size, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, latent_vf):
        return self.net(latent_vf.reshape(-1, self.channels, self.size, self.size))


class SpatialPolicy(MaskableMultiInputActorCriticPolicy):
    """
    MaskablePPO policy with the spatial action and value heads. Use it with the
    HnefataflPlanes extractor and net_arch {"pi": [], "vf": []}, so both heads
    receive the feature map untouched.

    `destination_head=True` (set through policy_kwargs) adds the destination-square
    planes to the action head; see SpatialActionHead. `graph_heads=True` uses the
    heads from graph_net.py instead: moves scored as edges between two squares, and
    for a graph network a value that respects the board's symmetry.
    """
    def __init__(self, *args, destination_head=False, graph_heads=False, **kwargs):
        self.destination_head = destination_head
        self.graph_heads = graph_heads
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data["destination_head"] = self.destination_head
        data["graph_heads"] = self.graph_heads
        return data

    def _build(self, lr_schedule) -> None:
        # SB3 first builds its default heads, including a dense layer from the whole
        # feature map to all 14641 actions. They are replaced below, so skip their
        # orthogonal initialisation: it took over 20 seconds every time a model was
        # created or loaded. The feature extractor still gets SB3's initialisation.
        ortho_init, self.ortho_init = self.ortho_init, False
        super()._build(lr_schedule)
        self.ortho_init = ortho_init
        if ortho_init and not isinstance(self.features_extractor, HnefataflGraph):
            self.features_extractor.apply(partial(self.init_weights, gain=np.sqrt(2)))
        channels = self.features_extractor.channels
        feature_map = channels * 11 * 11
        assert self.mlp_extractor.latent_dim_pi == feature_map and self.mlp_extractor.latent_dim_vf == feature_map, \
            "SpatialPolicy needs net_arch {pi: [], vf: []} so its heads see the feature map"
        if self.graph_heads:
            self.action_net = EdgeHead(channels)
            orbit = getattr(self.features_extractor, "orbit", None)
            self.value_net = SpatialValueHead(channels) if orbit is None else OrbitValueHead(channels, orbit)
        else:
            self.action_net = SpatialActionHead(channels, use_destination=self.destination_head)
            self.value_net = SpatialValueHead(channels)
        # Rebuild the optimiser so it covers the new heads' parameters.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class HybridMaskablePPO(MaskablePPO):
    """
    MaskablePPO that can run its gradient updates on a different device from the
    one it collects games on, and that can fine-tune a pretrained policy without
    forgetting it.

    Devices: playing games means evaluating one position at a time (every
    opponent move), which is fastest on the CPU. The PPO update pushes large
    batches through the conv tower, which is about ten times faster on the Mac
    GPU ("mps"). Set `train_device` and the policy, its optimiser state and the
    rollout buffer are moved there for each update and moved back afterwards.

    Fine-tuning (see `set_anchor`), for a model resumed from pretrain.py:
      * KL anchor: the loss gains beta * KL(pi_anchor || pi), the divergence of
        the current policy from a frozen copy of the starting policy, over the
        legal moves of each position in the batch. beta falls linearly from
        `kl_start` to `kl_end` over `kl_decay_updates` updates (one update is one
        call to train(), i.e. one rollout), so the policy is held close to what it
        imitated at first and allowed to move away later.
      * Critic warm-up: for the first `critic_warmup_updates` updates only the
        value head is trained, so the value estimates match the returns this
        training actually produces before they start steering the policy.
      * Policy ramp: after the warm-up the weight on the PPO policy loss (and the
        entropy bonus) rises linearly from 0 to 1 over `policy_ramp_updates`.
    Without an anchor and with no warm-up, train() is MaskablePPO's own.
    """
    train_device = None
    anchor_policy = None
    anchor_settings = None
    anchor_updates = 0

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["anchor_policy", "anchor_settings", "_value_optimizer"]

    def set_anchor(self, kl_start=0.5, kl_end=0.05, kl_decay_updates=60,
                   critic_warmup_updates=0, policy_ramp_updates=0, anchor=True):
        """Freezes a copy of the current policy as the anchor and stores the schedule."""
        self.anchor_settings = {
            "kl_start": float(kl_start), "kl_end": float(kl_end), "kl_decay_updates": int(kl_decay_updates),
            "critic_warmup_updates": int(critic_warmup_updates), "policy_ramp_updates": int(policy_ramp_updates),
        }
        self.anchor_policy = None
        if anchor:
            self.anchor_policy = copy.deepcopy(self.policy)
            self.anchor_policy.set_training_mode(False)
            for parameter in self.anchor_policy.parameters():
                parameter.requires_grad_(False)
        self.anchor_updates = 0
        self._value_optimizer = None

    def schedule(self):
        """(KL weight, policy-loss weight, critic only?) for the next update."""
        a = self.anchor_settings
        u = self.anchor_updates
        warmup = u < a["critic_warmup_updates"]
        after = u - a["critic_warmup_updates"]
        ramp = 1.0 if a["policy_ramp_updates"] <= 0 else min(1.0, (after + 1) / a["policy_ramp_updates"])
        if self.anchor_policy is None:
            beta = 0.0
        elif a["kl_decay_updates"] <= 0:
            beta = a["kl_end"]
        else:
            fraction = min(1.0, u / a["kl_decay_updates"])
            beta = a["kl_start"] + (a["kl_end"] - a["kl_start"]) * fraction
        return beta, (0.0 if warmup else ramp), warmup

    def _move_training_state(self, device):
        self.policy.to(device)
        if self.anchor_policy is not None:
            self.anchor_policy.to(device)
        for optimiser in (self.policy.optimizer, getattr(self, "_value_optimizer", None)):
            if optimiser is None:
                continue
            for state in optimiser.state.values():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to(device)
        self.rollout_buffer.device = device

    def train(self) -> None:
        if self.anchor_settings is None:
            update = super().train
        else:
            update = self._anchored_train
        if self.train_device is None or torch.device(self.train_device) == self.device:
            return update()
        self._move_training_state(torch.device(self.train_device))
        try:
            update()
        finally:
            self._move_training_state(self.device)

    def _evaluate(self, policy, observations, actions, masks):
        """Values, log-probabilities of `actions`, entropies and masked log-probabilities of every move."""
        features = policy.extract_features(observations)
        if policy.share_features_extractor:
            latent_pi, latent_vf = policy.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = policy.mlp_extractor.forward_actor(pi_features)
            latent_vf = policy.mlp_extractor.forward_critic(vf_features)
        distribution = policy._get_action_dist_from_latent(latent_pi)
        distribution.apply_masking(masks)
        values = policy.value_net(latent_vf)
        logits = distribution.distribution.logits  # already normalised and masked
        return values, distribution.log_prob(actions), distribution.entropy(), logits

    def _anchored_train(self) -> None:
        """MaskablePPO.train with the KL anchor, critic warm-up and policy ramp."""
        import torch.nn.functional as F
        from stable_baselines3.common.utils import explained_variance

        beta, policy_weight, critic_only = self.schedule()
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if critic_only and getattr(self, "_value_optimizer", None) is None:
            self._value_optimizer = torch.optim.AdamW(self.policy.value_net.parameters(),
                                                      lr=self.lr_schedule(self._current_progress_remaining))

        pg_losses, value_losses, entropy_losses, kl_losses, clip_fractions, approx_kls = [], [], [], [], [], []
        for _ in range(self.n_epochs):
            for data in self.rollout_buffer.get(self.batch_size):
                actions = data.actions.long().flatten()
                masks = data.action_masks
                values, log_prob, entropy, logits = self._evaluate(self.policy, data.observations, actions, masks)
                values = values.flatten()
                value_loss = F.mse_loss(data.returns, values)
                value_losses.append(value_loss.item())

                if critic_only:
                    # Only the value head learns; the shared features and the policy stay put.
                    self._value_optimizer.zero_grad()
                    (self.vf_coef * value_loss).backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.value_net.parameters(), self.max_grad_norm)
                    self._value_optimizer.step()
                    self.policy.optimizer.zero_grad()
                    continue

                advantages = data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = torch.exp(log_prob - data.old_log_prob)
                policy_loss = -torch.min(advantages * ratio,
                                         advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)).mean()
                entropy_loss = -torch.mean(entropy)

                kl = torch.zeros((), device=values.device)
                if beta > 0:
                    with torch.no_grad():
                        anchor_logits = self._evaluate(self.anchor_policy, data.observations, actions, masks)[3]
                    legal = torch.as_tensor(masks, device=logits.device).reshape(logits.shape).bool()
                    anchor_probs = torch.softmax(anchor_logits, dim=1)
                    terms = anchor_probs * (torch.log_softmax(anchor_logits, dim=1) - torch.log_softmax(logits, dim=1))
                    kl = torch.where(legal, terms, torch.zeros_like(terms)).sum(dim=1).mean()

                loss = (policy_weight * (policy_loss + self.ent_coef * entropy_loss)
                        + self.vf_coef * value_loss + beta * kl)

                pg_losses.append(policy_loss.item())
                entropy_losses.append(entropy_loss.item())
                kl_losses.append(kl.item())
                clip_fractions.append(torch.mean((torch.abs(ratio - 1) > clip_range).float()).item())
                with torch.no_grad():
                    log_ratio = log_prob - data.old_log_prob
                    approx_kls.append(torch.mean((torch.exp(log_ratio) - 1) - log_ratio).item())

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1

        self.anchor_updates += 1
        explained = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/explained_variance", explained)
        self.logger.record("train/anchor_kl_coef", beta)
        self.logger.record("train/policy_loss_weight", policy_weight)
        if pg_losses:
            self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
            self.logger.record("train/entropy_loss", np.mean(entropy_losses))
            self.logger.record("train/anchor_kl", np.mean(kl_losses))
            self.logger.record("train/clip_fraction", np.mean(clip_fractions))
            self.logger.record("train/approx_kl", np.mean(approx_kls))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")


# Opponents that are not checkpoints. Their ratings are held fixed.
FIXED_OPPONENTS = ("random", "scripted", "scripted_soft", "heuristic", "heuristic_soft")


class OpponentPool:
    """
    The opponents a learning agent can be matched with: the other side's current
    model ("latest_*"), its recent checkpoints ("*_iter_N"), and fixed opponents.

    `fixed_opponents` maps a fixed opponent's name to the probability of facing
    it: "random", "scripted" (the one-ply player in scripted.py), "scripted_soft"
    (the same, playing a random move half the time), "heuristic" (the two-ply
    player in scripted.py) or "heuristic_soft" (the same, playing a random move a
    quarter of the time). The remaining probability goes
    to self-play opponents. Without it, "random" is simply one more name in the
    self-play draw, as in the original training setup.
    """
    def __init__(self, rule_config=None, fixed_opponents=None, scripted_soft_epsilon=0.5, heuristic_soft_epsilon=0.25):
        self.pool = {} # name -> {"model": model, "elo": float}
        self.fixed_probs = dict(fixed_opponents or {})
        unknown = set(self.fixed_probs) - set(FIXED_OPPONENTS)
        if unknown:
            raise ValueError(f"Unknown fixed opponents: {sorted(unknown)}. Choose from {FIXED_OPPONENTS}.")
        if sum(self.fixed_probs.values()) > 1.0 + 1e-9:
            raise ValueError("fixed_opponents probabilities add up to more than 1.")

        self.add_opponent("random", None, 1000.0)
        if "scripted" in self.fixed_probs:
            self.add_opponent("scripted", ScriptedAgent(rule_config), 1000.0)
        if "scripted_soft" in self.fixed_probs:
            self.add_opponent("scripted_soft", ScriptedAgent(rule_config, epsilon=scripted_soft_epsilon), 1000.0)
        if "heuristic" in self.fixed_probs:
            self.add_opponent("heuristic", heuristic_player(rule_config), 1000.0)
        if "heuristic_soft" in self.fixed_probs:
            self.add_opponent("heuristic_soft", heuristic_player(rule_config, epsilon=heuristic_soft_epsilon), 1000.0)

    def add_opponent(self, name, model, elo=1000.0):
        self.pool[name] = {"model": model, "elo": elo}

    def prune_historical(self, prefix, max_keep):
        """
        Keep only the most recent `max_keep` historical opponents named
        f"{prefix}_iter_*", evicting the oldest so the pool (and memory) stays
        bounded. "random" and "latest_*" entries are never pruned.
        """
        hist = [n for n in self.pool if n.startswith(f"{prefix}_iter_")]
        # dict preserves insertion order, so the oldest checkpoints come first
        for name in hist[:max(0, len(hist) - max_keep)]:
            self.pool.pop(name, None)

    def get_elo(self, name, default=1000.0):
        # An opponent can be pruned from the pool while a game against it is still
        # being played (prune_historical runs at every checkpoint), so a missing
        # name is not an error.
        entry = self.pool.get(name)
        return entry["elo"] if entry is not None else default

    def update_model(self, name, model):
        if name in self.pool:
            self.pool[name]["model"] = model
        else:
            self.add_opponent(name, model)

    def update_elo(self, name1, name2, score1):
        r1 = self.get_elo(name1)
        r2 = self.get_elo(name2)
        K = 32.0
        expected1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        expected2 = 1.0 / (1.0 + 10.0 ** ((r1 - r2) / 400.0))
        if name1 not in FIXED_OPPONENTS and name1 in self.pool:
            self.pool[name1]["elo"] = r1 + K * (score1 - expected1)
        if name2 not in FIXED_OPPONENTS and name2 in self.pool:
            self.pool[name2]["elo"] = r2 + K * ((1.0 - score1) - expected2)

    def sample_opponent(self, target_elo, valid_prefix, use_elo_ranking=True):
        # Fixed opponents with an explicit probability are drawn first.
        draw, cumulative = np.random.random(), 0.0
        for name, prob in self.fixed_probs.items():
            cumulative += prob
            if draw < cumulative:
                return name, self.pool[name]["model"], self.pool[name]["elo"]

        names = [n for n in self.pool.keys() if n.startswith(valid_prefix) or n == f"latest_{valid_prefix}"]
        if "random" not in self.fixed_probs:
            names.append("random")

        if not use_elo_ranking:
            chosen_name = np.random.choice(names)
            return chosen_name, self.pool[chosen_name]["model"], self.pool[chosen_name]["elo"]
            
        elos = np.array([self.pool[n]["elo"] for n in names])
        diffs = np.abs(elos - target_elo)
        probs = np.exp(-diffs / 200.0)
        probs = probs / np.sum(probs)
        chosen_name = np.random.choice(names, p=probs)
        return chosen_name, self.pool[chosen_name]["model"], self.pool[chosen_name]["elo"]

class OpponentWrapper(gym.Wrapper):

    """
    A wrapper that allows a single agent to train against a fixed opponent.
    It automatically handles the opponent's turn by querying their model.

    `shaping`, if given, is a dict {"weight": w, "gamma": g} that turns on
    potential-based reward shaping with the hand-written potential in
    heuristics.py. Each step of the learner, which spans its own move and the
    opponent's reply, earns an extra w * (g * Phi(s') - Phi(s)), where s and s'
    are consecutive positions with the learner to move and Phi is scored from
    the learner's side; Phi is 0 once the game is over. Because s and s' are the
    learner's own consecutive states, the extra terms telescope over a game and
    leave the best policy unchanged when g equals PPO's gamma (Ng et al., 1999).
    """
    def __init__(self, env, playing_as, agent_name, opponent_pool, opponent_prefix, use_elo_ranking=True, opponent_mcts_sims=0, shaping=None):
        super().__init__(env)
        # playing_as: 0 for Attacker, 1 for Defender
        self.playing_as = playing_as 
        self.agent_name = agent_name
        self.pool = opponent_pool
        self.opponent_prefix = opponent_prefix
        self.use_elo_ranking = use_elo_ranking
        self.current_opponent_name = None
        self.opponent_model = None
        self.opponent_mcts_sims = opponent_mcts_sims
        self.shaping = shaping if shaping and shaping.get("weight", 0) else None
        self._phi = 0.0

    def _potential(self, terminated):
        if terminated:
            return 0.0
        return potential_for(self.env.unwrapped.board, self.playing_as)

    def _opponent_action(self, obs):
        """The current opponent's move in the position `obs`."""
        mask = self.env.unwrapped.valid_action_mask()
        if self.opponent_model is None:
            # Random opponent
            return int(np.random.choice(np.where(mask)[0]))

        if self.opponent_mcts_sims > 0 and self.current_opponent_name not in FIXED_OPPONENTS:
            attacker_model = self.opponent_model if self.playing_as == 1 else self.pool.pool.get("latest_attacker", {}).get("model")
            defender_model = self.opponent_model if self.playing_as == 0 else self.pool.pool.get("latest_defender", {}).get("model")
            attacker_model = attacker_model or self.opponent_model
            defender_model = defender_model or self.opponent_model

            mcts_obj = MCTS(attacker_model, defender_model)
            sim_env = copy.deepcopy(self.env.unwrapped)
            return int(mcts_obj.search(sim_env, self.opponent_mcts_sims))

        opp_action, _ = self.opponent_model.predict(obs, action_masks=mask, deterministic=False)
        return int(opp_action)

    def step(self, action):
        # 1. Execute the learning agent's action
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # 2. If the game continues, allow the opponent to take their turns
        while not (terminated or truncated) and obs["current_player"] != self.playing_as:
            obs, opp_reward, terminated, truncated, info = self.env.step(self._opponent_action(obs))
            
            # If the opponent ended the game with an invalid move (it had no legal
            # move and got -10), do not give the learning agent +10. Just give 0.
            if info.get("error") == "invalid_move":
                reward = 0.0
            elif terminated:
                reward = -opp_reward

        if self.shaping is not None:
            phi_next = self._potential(terminated)
            reward += self.shaping["weight"] * (self.shaping["gamma"] * phi_next - self._phi)
            self._phi = phi_next
            info["shaping_potential"] = phi_next

        if terminated or truncated:
            if info.get("is_attacker_win", 0.0) == 1.0:
                score = 1.0 if self.playing_as == 0 else 0.0
            elif info.get("is_defender_win", 0.0) == 1.0:
                score = 1.0 if self.playing_as == 1 else 0.0
            elif info.get("is_draw", 0.0) == 1.0:
                score = 0.5
            else:
                score = 0.5
                
            if self.current_opponent_name is not None:
                if self.use_elo_ranking:
                    self.pool.update_elo(self.agent_name, self.current_opponent_name, score)
                info["opponent_elo"] = self.pool.get_elo(self.current_opponent_name)
                info["agent_elo"] = self.pool.get_elo(self.agent_name)

        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        
        target_elo = self.pool.get_elo(self.agent_name)
        opp_name, opp_model, opp_elo = self.pool.sample_opponent(target_elo, self.opponent_prefix, self.use_elo_ranking)
        self.current_opponent_name = opp_name
        self.opponent_model = opp_model
        
        # If the learning agent is the Defender (1), the Attacker (0) goes first.
        # We must fast-forward the environment so the learning agent starts on its own turn.
        while obs["current_player"] != self.playing_as:
            obs, opp_reward, terminated, truncated, info = self.env.step(self._opponent_action(obs))
            if terminated or truncated:
                # Rare edge case: game ends on the very first random move
                if info.get("is_attacker_win", 0.0) == 1.0:
                    score = 1.0 if self.playing_as == 0 else 0.0
                elif info.get("is_defender_win", 0.0) == 1.0:
                    score = 1.0 if self.playing_as == 1 else 0.0
                elif info.get("is_draw", 0.0) == 1.0:
                    score = 0.5
                else:
                    score = 0.5
                
                if self.use_elo_ranking:
                    self.pool.update_elo(self.agent_name, self.current_opponent_name, score)
                info["opponent_elo"] = self.pool.get_elo(self.current_opponent_name)
                info["agent_elo"] = self.pool.get_elo(self.agent_name)
                break

        self._phi = self._potential(False) if self.shaping is not None else 0.0
        return obs, info

class CustomTensorboardCallback(BaseCallback):
    """
    Custom callback for logging additional metrics to TensorBoard.
    Reads custom keys from the ep_info_buffer populated by the Monitor wrapper.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        if len(self.model.ep_info_buffer) > 0:
            keys_to_log = [
                "is_attacker_win", 
                "is_defender_win", 
                "is_draw", 
                "attacker_pieces_lost_pct", 
                "defender_pieces_lost_pct",
                "opponent_elo",
                "agent_elo"
            ]
            for key in keys_to_log:
                if any(key in ep_info for ep_info in self.model.ep_info_buffer):
                    values = [ep_info[key] for ep_info in self.model.ep_info_buffer if key in ep_info]
                    self.logger.record(f"game/{key}", np.mean(values))
        return True

    def _on_rollout_end(self) -> None:
        pass

class HnefataflTransformer(HnefataflPlanes):
    """
    A small transformer over the 121 squares: each square is a token built from
    its input planes (with rays, if set) plus a learned position embedding, and
    every layer lets each square attend to every other. Outputs the same
    (channels, 11, 11) feature map as HnefataflPlanes, so the spatial heads work
    unchanged. Use with network_architecture "transformer".
    """
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 0, channels: int = 64, blocks: int = 4,
                 heads: int = 4, rays: bool = True, **_):
        super().__init__(observation_space, channels=channels, blocks=0, rays=rays)
        in_planes = 8 + (24 if rays else 0)
        self.embed = nn.Linear(in_planes, channels)
        self.position = nn.Parameter(torch.randn(121, channels) * 0.02)
        layer = nn.TransformerEncoderLayer(channels, heads, dim_feedforward=2 * channels, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(channels)

    def forward(self, observations) -> torch.Tensor:
        x = self.planes(observations).flatten(2).transpose(1, 2)  # (batch, 121, planes)
        x = self.norm(self.encoder(self.embed(x) + self.position))
        return x.transpose(1, 2).flatten(1)  # (batch, channels * 121), channel-major like the conv tower


FEATURE_EXTRACTORS = {"mlp": HnefataflMLP, "resnet": HnefataflResNet, "cnn": HnefataflCNN, "spatial": HnefataflPlanes, "transformer": HnefataflTransformer,
                      "graph": HnefataflGraph}


def policy_class_for(config):
    """The policy passed to MaskablePPO: the spatial policy, or SB3's stock one."""
    if config.get("network_architecture", "cnn").lower() in ("spatial", "transformer", "graph"):
        return SpatialPolicy
    return "MultiInputPolicy"


def build_policy_kwargs(config):
    """
    Builds the policy_kwargs passed to MaskablePPO from a loaded config.

    Works on a copy: the classes added here (feature extractor, optimiser,
    activation) must not end up in `config`, because `config` is saved next to the
    run and has to stay plain YAML that yaml.safe_load can read back.
    """
    policy_kwargs = copy.deepcopy(config.get("policy_kwargs") or {})

    net_arch_type = config.get("network_architecture", "cnn").lower()
    policy_kwargs["features_extractor_class"] = FEATURE_EXTRACTORS.get(net_arch_type, HnefataflCNN)
    if net_arch_type in ("spatial", "transformer", "graph"):
        # The spatial heads read the feature map directly.
        policy_kwargs["net_arch"] = {"pi": [], "vf": []}

    if config.get("use_adamw", True):
        policy_kwargs["optimizer_class"] = torch.optim.AdamW

    # Use ReLU activation instead of SB3's default Tanh
    policy_kwargs["activation_fn"] = nn.ReLU
    return policy_kwargs


def train_agents(config_path, max_minutes=None):
    # Load YAML configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    use_elo_ranking = config.get("use_elo_ranking", True)
    opponent_mcts_sims = config.get("opponent_mcts_sims", 0)
    training_iterations = config.get("training_iterations", 500)
    steps_per_iteration = config.get("steps_per_iteration", 10000)
    checkpoint_frequency = config.get("checkpoint_frequency", 10)
    max_pool_per_role = config.get("max_pool_per_role", 10)
    save_replay_gifs = config.get("save_replay_gifs", True)
    ppo_kwargs = config.get("ppo_hyperparams", {})
    policy_kwargs = build_policy_kwargs(config)
    
    device_config = config.get("device", "auto")
    if device_config == "auto":
        DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        DEVICE = device_config
    print(f"Using device: {DEVICE}")
    train_device = config.get("train_device")
    if train_device == "mps" and not torch.backends.mps.is_available():
        train_device = None
    if train_device:
        print(f"Gradient updates run on: {train_device}")

    print(f"Using {policy_kwargs['features_extractor_class'].__name__} feature extractor")
    if "optimizer_class" in policy_kwargs:
        print("Using AdamW optimizer")

    # Create timestamped run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(".", "runs", f"run_{timestamp}")
    log_dir = os.path.join(run_dir, "logs")
    model_dir = os.path.join(run_dir, "models")
    
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # Save a copy of the config in the run directory for reproducibility
    with open(os.path.join(run_dir, "config.yaml"), 'w') as f:
        yaml.safe_dump(config, f, default_flow_style=False)
        
    print(f"Run directory created at: {run_dir}")
    
    n_envs = config.get("n_envs", 1)
    rule_config = config.get("rule_config", {})
    
    global_pool = OpponentPool(rule_config, config.get("fixed_opponents"))
    shaping = None
    if config.get("reward_shaping"):
        # The shaping discount must match PPO's for the best policy to stay the same.
        shaping = {"weight": float(config["reward_shaping"].get("weight", 1.0)),
                   "gamma": float(ppo_kwargs.get("gamma", 0.99))}
        print(f"Potential-based reward shaping: {shaping}")
    if global_pool.fixed_probs:
        print(f"Fixed opponents: {global_pool.fixed_probs}")
    global_pool.add_opponent("latest_attacker", None, config.get("resume_attacker_elo", 1000.0))
    global_pool.add_opponent("latest_defender", None, config.get("resume_defender_elo", 1000.0))

    # Create vectorised environments
    attacker_env_fns = [make_env(0, "latest_attacker", global_pool, "defender", use_elo_ranking, rule_config, opponent_mcts_sims, shaping) for _ in range(n_envs)]
    defender_env_fns = [make_env(1, "latest_defender", global_pool, "attacker", use_elo_ranking, rule_config, opponent_mcts_sims, shaping) for _ in range(n_envs)]
    
    monitored_attacker_env = DummyVecEnv(attacker_env_fns)
    monitored_defender_env = DummyVecEnv(defender_env_fns)
    
    from stable_baselines3.common.logger import configure

    print("Initialising models with Action Masking...")
    
    # 3. Switch to MaskablePPO and pass the masked environments
    # A resumed model normally keeps the hyperparameters it was saved with. Apply
    # the config's PPO settings instead, so a run can fine-tune a pretrained model
    # with, for example, a lower learning rate.
    resume_overrides = {"tensorboard_log": log_dir, **ppo_kwargs}
    resume_attacker_path = config.get("resume_attacker_model")
    if resume_attacker_path:
        print(f"Resuming Attacker model from {resume_attacker_path}...")
        attacker_model = HybridMaskablePPO.load(
            resume_attacker_path, 
            env=monitored_attacker_env, 
            device=DEVICE,
            custom_objects=resume_overrides
        )
    else:
        attacker_model = HybridMaskablePPO(
            policy_class_for(config),
            monitored_attacker_env, 
            verbose=1, 
            tensorboard_log=log_dir,
            policy_kwargs=policy_kwargs, 
            device=DEVICE, 
            **ppo_kwargs
        )
        
    # Explicitly configure a single persistent logger for the Attacker
    attacker_logger = configure(os.path.join(log_dir, "Attacker_PPO"), ["stdout", "tensorboard"])
    attacker_model.set_logger(attacker_logger)
    
    resume_defender_path = config.get("resume_defender_model")
    if resume_defender_path:
        print(f"Resuming Defender model from {resume_defender_path}...")
        defender_model = HybridMaskablePPO.load(
            resume_defender_path, 
            env=monitored_defender_env, 
            device=DEVICE,
            custom_objects=resume_overrides
        )
    else:
        defender_model = HybridMaskablePPO(
            policy_class_for(config),
            monitored_defender_env, 
            verbose=1, 
            tensorboard_log=log_dir,
            policy_kwargs=policy_kwargs,
            device=DEVICE,
            **ppo_kwargs
        )
    # Explicitly configure a single persistent logger for the Defender
    defender_logger = configure(os.path.join(log_dir, "Defender_PPO"), ["stdout", "tensorboard"])
    defender_model.set_logger(defender_logger)

    attacker_model.train_device = train_device
    defender_model.train_device = train_device

    # Fine-tuning a pretrained model: KL anchor to the starting policy, critic
    # warm-up and policy-loss ramp (see HybridMaskablePPO).
    fine_tune = dict(config.get("fine_tune") or {})
    if fine_tune:
        # To continue an interrupted fine-tuning run from one of its checkpoints, keep
        # the original starting models as anchors (anchor_*_model) and resume the
        # schedule where it stopped (start_update).
        anchors = {"attacker": fine_tune.pop("anchor_attacker_model", None),
                   "defender": fine_tune.pop("anchor_defender_model", None)}
        start_update = int(fine_tune.pop("start_update", 0))
        for side, model in (("attacker", attacker_model), ("defender", defender_model)):
            model.set_anchor(**fine_tune)
            if anchors[side]:
                anchor = MaskablePPO.load(anchors[side], device=DEVICE).policy
                anchor.set_training_mode(False)
                for parameter in anchor.parameters():
                    parameter.requires_grad_(False)
                model.anchor_policy = anchor
            model.anchor_updates = start_update
        print(f"Fine-tuning schedule: {config.get('fine_tune')}")

    # Update pool with initialized models
    global_pool.update_model("latest_attacker", attacker_model)
    global_pool.update_model("latest_defender", defender_model)
    
    # Initialize our custom logging callback
    custom_callback = CustomTensorboardCallback()
    
    import copy
    
    print("\n--- Commencing Alternating Training Loop ---")
    start_time = time.time()
    for i in range(training_iterations):
        print(f"\n--- Iteration {i+1}/{training_iterations} ---")
        
        att_elo = global_pool.get_elo("latest_attacker")
        def_elo = global_pool.get_elo("latest_defender")
        
        # Train Attacker
        if use_elo_ranking and att_elo > def_elo + 200:
            print(f"Deferring Attacker's training turn... (Attacker Elo: {att_elo:.0f}, Defender Elo: {def_elo:.0f})")
        else:
            print("Training Attacker...")
            attacker_model.learn(
                total_timesteps=steps_per_iteration, 
                reset_num_timesteps=False, 
                callback=custom_callback
            )
            global_pool.update_model("latest_attacker", attacker_model)
        
        # Re-fetch both Elos in case they changed during the Attacker's training turn
        att_elo = global_pool.get_elo("latest_attacker")
        def_elo = global_pool.get_elo("latest_defender")
        
        # Train Defender
        if use_elo_ranking and def_elo > att_elo + 200:
            print(f"Deferring Defender's training turn... (Defender Elo: {def_elo:.0f}, Attacker Elo: {att_elo:.0f})")
        else:
            print("Training Defender...")
            defender_model.learn(
                total_timesteps=steps_per_iteration, 
                reset_num_timesteps=False, 
                callback=custom_callback
            )
            global_pool.update_model("latest_defender", defender_model)

        # Stop cleanly once the time budget is used up, saving a checkpoint first
        out_of_time = max_minutes is not None and (time.time() - start_time) > max_minutes * 60
        if out_of_time:
            print(f"Time budget of {max_minutes} minutes reached after iteration {i+1}.")

        # Periodically save checkpoints and add to pool
        if (i + 1) % checkpoint_frequency == 0 or out_of_time:
            print(f"Saving checkpoints for iteration {i+1}...")
            att_path = os.path.join(model_dir, f"ppo_attacker_iter_{i+1}")
            def_path = os.path.join(model_dir, f"ppo_defender_iter_{i+1}")
            attacker_model.save(att_path)
            defender_model.save(def_path)
            
            # Add historical versions to pool with current Elo
            att_elo = global_pool.get_elo("latest_attacker")
            def_elo = global_pool.get_elo("latest_defender")
            
            hist_attacker = MaskablePPO.load(att_path, device=DEVICE)
            hist_defender = MaskablePPO.load(def_path, device=DEVICE)
            
            global_pool.add_opponent(f"attacker_iter_{i+1}", hist_attacker, att_elo)
            global_pool.add_opponent(f"defender_iter_{i+1}", hist_defender, def_elo)

            # Bound the opponent pool so historical models don't accumulate in
            # memory indefinitely (each is a full model resident on DEVICE).
            global_pool.prune_historical("attacker", max_pool_per_role)
            global_pool.prune_historical("defender", max_pool_per_role)
            gc.collect()

            # Generate GIF of the new agents playing each other
            if save_replay_gifs:
                try:
                    print(f"Generating GIF replay for iteration {i+1}...")
                    from visualiser import generate_animation
                    gif_path = os.path.join(model_dir, f"replay_iter_{i+1}.gif")
                    generate_animation(att_path, def_path, gif_path, rule_config=rule_config)
                except Exception as e:
                    print(f"Error generating GIF: {e}")

        if out_of_time:
            break

    # Save the final models in the timestamped directory
    print("\nTraining complete. Saving models...")
    attacker_model.save(os.path.join(model_dir, "ppo_hnefatafl_attacker"))
    defender_model.save(os.path.join(model_dir, "ppo_hnefatafl_defender"))
    print(f"Models saved successfully to {model_dir}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hnefatafl RL Agents")
    parser.add_argument(
        '--config', 
        type=str, 
        default='config.yaml', 
        help='Path to the configuration file (default: config.yaml)'
    )
    parser.add_argument(
        '--max-minutes',
        type=float,
        default=None,
        help='Stop after this many minutes, saving a checkpoint first (default: run all iterations)'
    )
    args = parser.parse_args()

    train_agents(args.config, max_minutes=args.max_minutes)