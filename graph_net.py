"""
Graph neural networks for the board, with a policy head that scores moves as edges.

The board is a graph with one node per square. Its edges follow how pieces move
and capture, so they change with the position. From every square, in each of the
four directions, there is:

  step    an edge to the next square, whatever is on it (captures happen here);
  sight   an edge to the first piece along the line (what a slide runs into);
  near    the same edge weighted by 1 / distance;
  slide   edges to every empty square before that piece (where a slide can stop),
          averaged.

A move is itself an edge, from its start square to its landing square, so EdgeHead
scores it from the features of the two nodes it joins. The 121 x 121 scores are
exactly the environment's action space (action = start * 121 + landing).

With `symmetric=True` the network treats the four directions alike. Opposite
directions are combined in pairs, because a capture needs enemies on opposite
sides, by a function that ignores which is which. The policy then turns with the
board: rotate or reflect a position and the move scores rotate or reflect with it,
without having to learn that from eight times the data. With `symmetric=False`
every direction has its own weights, as in a convolution.

Two optional extras, both keeping the symmetry:

  context   every square also hears from the king's square and from the average of
            the whole board, through a small MLP. Lines of sight carry local tactics;
            this carries "how is the king doing" everywhere in one step;
  rules     (with context) every position comes with a description of its rules. It
            reaches every layer, and the squares where the king may escape or where only
            he may stop are marked, so one network can play many variants;
  attention layers marked "A" in `pattern` let every square attend to every other,
            biased by how the two are placed (their distance along rows and columns,
            and whether they are in sight of each other).
"""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

SIZE, N = 11, 121
RULE_INPUTS = 16  # numbers describing the rules, in the order of rules_vector() in engine.c
ESCAPE_AT_EDGE = 10
STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # opposite directions are neighbours in this list
RESTRICTED = (0, 10, 110, 120, 60)
EDGE_TYPES = 4


def symmetries():
    """The 8 rotations and reflections, as permutations: square s goes to perm[k][s]."""
    grid = np.arange(N).reshape(SIZE, SIZE)
    out = []
    for flip in (False, True):
        for turns in range(4):
            moved = np.rot90(np.fliplr(grid) if flip else grid, turns)
            perm = np.empty(N, dtype=np.int64)
            perm[moved.reshape(-1)] = np.arange(N)
            out.append(perm)
    return np.stack(out)


def ray_table():
    """rays[d, s, k]: the square k + 1 steps from s in direction d, or N if off the board."""
    rays = np.full((4, N, SIZE - 1), N, dtype=np.int64)
    for d, (dr, dc) in enumerate(STEPS):
        for s in range(N):
            for k in range(1, SIZE):
                r, c = s // SIZE + dr * k, s % SIZE + dc * k
                if 0 <= r < SIZE and 0 <= c < SIZE:
                    rays[d, s, k - 1] = r * SIZE + c
    return rays


class PartNorm(nn.LayerNorm):
    """
    Layer normalisation in two parts, the first `first` channels and the rest. A network
    that is given more channels (grow.py) keeps the old ones normalised exactly as before.
    """

    def __init__(self, channels, first=0):
        super().__init__(channels)
        self.first = first

    def forward(self, x):
        if not self.first:
            return super().forward(x)
        parts = [nn.functional.layer_norm(part, part.shape[-1:], eps=self.eps) for part in (x[..., :self.first], x[..., self.first:])]
        return torch.cat(parts, dim=-1) * self.weight + self.bias


class GraphLayer(nn.Module):
    """One round of messages: h + MLP(own features, messages along each axis)."""

    def __init__(self, channels, symmetric, message=16, context=False, rule_inputs=0, grown_from=0):
        super().__init__()
        self.symmetric = symmetric
        self.context = nn.Sequential(nn.Linear(2 * channels + rule_inputs, channels), nn.ReLU(), nn.Linear(channels, channels)) if context else None
        # Messages are narrower than the node features: there are 16 for every square
        # (4 directions, 4 edge types), and moving them around is most of the cost.
        self.message = nn.Linear(channels, message, bias=False)
        if symmetric:
            # Per axis, from the unordered pair of opposite directions: sum and product.
            self.axis = nn.Linear(2 * EDGE_TYPES * message, channels)
        else:
            self.axis = nn.Linear(4 * EDGE_TYPES * message, channels)
        self.own = nn.Linear(channels, channels)
        self.out = nn.Linear(channels, channels)
        self.norm = PartNorm(channels, grown_from)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h, gather, king, seen, rules=None):
        x = self.norm(h)
        m = gather(self.message(x))  # (batch, 4 directions, squares, edge types * message width)
        if self.symmetric:
            first, second = m[:, 0::2], m[:, 1::2]
            pair = torch.cat([first + second, first * second], dim=-1)
            along = torch.relu(self.axis(pair)).sum(dim=1)
        else:
            along = torch.relu(self.axis(m.permute(0, 2, 1, 3).flatten(2)))
        total = self.own(x) + along
        if self.context is not None:
            total = total + self.context(torch.cat([x.mean(dim=1), (x * king).sum(dim=1)] + ([] if rules is None else [rules]), dim=1))[:, None]
        return h + self.out(torch.relu(total))


def pair_classes():
    """For each pair of squares, a number shared by exactly the pairs with the same (sorted) row and column distances."""
    r, c = np.divmod(np.arange(N), SIZE)
    dr, dc = np.abs(r[:, None] - r[None]), np.abs(c[:, None] - c[None])
    return np.maximum(dr, dc) * SIZE + np.minimum(dr, dc)


class AttentionLayer(nn.Module):
    """Every square attends to every other, biased by their placement and by whether they are in sight."""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads, self.width = heads, channels // heads
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.register_buffer("pair", torch.as_tensor(pair_classes()))
        self.place = nn.Parameter(torch.zeros(heads, SIZE * SIZE))
        self.sight = nn.Parameter(torch.zeros(heads))
        self.out = nn.Linear(channels, channels)
        self.mlp = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 2 * channels), nn.ReLU(), nn.Linear(2 * channels, channels))
        for last in (self.out, self.mlp[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, h, gather, king, seen, rules=None):
        batch = h.shape[0]
        q, k, v = self.qkv(self.norm(h)).reshape(batch, N, 3, self.heads, self.width).permute(2, 0, 3, 1, 4)
        bias = self.place[:, self.pair][None] + self.sight[None, :, None, None] * seen[:, None]
        mixed = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        h = h + self.out(mixed.transpose(1, 2).reshape(batch, N, -1))
        return h + self.mlp(h)


class HnefataflGraph(BaseFeaturesExtractor):
    """Graph network over the squares. Returns (channels, 11, 11) features, flattened."""

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 0, channels: int = 64, blocks: int = 6,
                 symmetric: bool = True, context: bool = False, pattern: str = None,
                 rule_inputs: int = 0, grown_from: int = 0):
        super().__init__(observation_space, channels * N)
        pattern = pattern or "G" * blocks  # one letter per layer: G graph, A attention
        self.channels = channels
        self.register_buffer("rays", torch.as_tensor(ray_table()))
        self.register_buffer("inverse_distance", 1.0 / torch.arange(1, SIZE, dtype=torch.float32))
        # Squares that a rotation or reflection can swap share one position embedding.
        orbit = np.unique(symmetries().min(axis=0), return_inverse=True)[1] if symmetric else np.arange(N)
        self.register_buffer("orbit", torch.as_tensor(orbit.reshape(-1)))
        self.place = nn.Embedding(int(orbit.max()) + 1, channels)
        nn.init.normal_(self.place.weight, std=0.1)
        # piece on the square (empty, attacker, defender, king) for each side to move
        self.piece = nn.Embedding(8, channels)
        self.layers = nn.ModuleList([AttentionLayer(channels) if kind == "A" else GraphLayer(channels, symmetric, context=context, rule_inputs=rule_inputs, grown_from=grown_from)
                                     for kind in pattern])
        self.attends, self.rule_inputs, self.grown_from = "A" in pattern, rule_inputs, grown_from
        if rule_inputs:
            self.rules = nn.Linear(rule_inputs, channels, bias=False)
            self.goal, self.special = (nn.Parameter(0.1 * torch.randn(channels)) for _ in range(2))
            r, c = np.divmod(np.arange(N), SIZE)
            edge = (np.minimum(r, c) == 0) | (np.maximum(r, c) == SIZE - 1)
            corner = np.isin(np.arange(N), RESTRICTED[:4])
            for name, squares in (("edge", edge), ("corner", corner), ("throne", np.arange(N) == N // 2)):
                self.register_buffer(name, torch.as_tensor(squares).float())
        self.norm = PartNorm(channels, grown_from)

    def edges(self, board):
        """
        The two kinds of edge that depend on the position, as matrices
        (batch, 4 directions * squares, squares), and 1 / distance to the piece in sight.
        """
        batch = board.shape[0]
        occupied = torch.cat([board != 0, torch.ones(batch, 1, dtype=torch.bool, device=board.device)], dim=1)
        hit = occupied[:, self.rays.reshape(-1)].reshape(batch, 4, N, SIZE - 1)
        met = torch.cumsum(hit.to(torch.int32), dim=-1)
        sight, slide = (hit & (met == 1)).float(), (met == 0).float()
        near = (sight * self.inverse_distance).sum(dim=-1, keepdim=True)
        slide = slide / slide.sum(dim=-1, keepdim=True).clamp(min=1.0)
        into = self.rays.expand(batch, -1, -1, -1)

        def matrix(weights):  # node N, off the board, sends nothing: drop its column
            full = weights.new_zeros(batch, 4, N, N + 1).scatter_(3, into, weights)
            return full[..., :N].reshape(batch, 4 * N, N)
        # Off-board entries of a line share one column, so an edge may be written there twice; it is dropped.
        return matrix(sight), matrix(slide), near

    def forward(self, observations) -> torch.Tensor:
        board = observations["board"].long().reshape(-1, N)
        mover = torch.flatten(observations["current_player"].float(), start_dim=1).argmax(dim=1)
        h = self.piece(board + 4 * mover[:, None]) + self.place(self.orbit)
        rules = observations["rules"] if self.rule_inputs else None
        if rules is not None:
            at_edge = rules[:, ESCAPE_AT_EDGE, None]
            goal = at_edge * self.edge + (1 - at_edge) * self.corner
            special = self.throne + (1 - at_edge) * self.corner
            h = h + self.rules(rules)[:, None] + goal[..., None] * self.goal + special[..., None] * self.special
        batch = board.shape[0]
        with torch.no_grad():
            sight_edges, slide_edges, near = self.edges(board)
            king = (board == 3).float()[..., None]
            seen = sight_edges.reshape(batch, 4, N, N).sum(dim=1) if self.attends else None

        def gather(x):
            """Messages (batch, 4, N, edge types * message width)."""
            c = x.shape[-1]
            grid = nn.functional.pad(x.reshape(batch, SIZE, SIZE, c), (0, 0, 1, 1, 1, 1))
            step = torch.stack([grid[:, 1 + r:SIZE + 1 + r, 1 + k:SIZE + 1 + k] for r, k in STEPS], dim=1)
            sight = torch.bmm(sight_edges, x).reshape(batch, 4, N, c)
            slide = torch.bmm(slide_edges, x).reshape(batch, 4, N, c)
            return torch.cat([step.reshape(batch, 4, N, c), sight, sight * near, slide], dim=-1)

        for layer in self.layers:
            h = layer(h, gather, king, seen, rules)
        return self.norm(h).transpose(1, 2).flatten(1)


class EdgeHead(nn.Module):
    """Scores every (start, landing) pair from the features of the two squares."""

    def __init__(self, channels, dim=32):
        super().__init__()
        self.channels, self.scale = channels, dim ** -0.5
        self.start, self.land = nn.Linear(channels, dim), nn.Linear(channels, dim)
        self.start_bias, self.land_bias = nn.Linear(channels, 1), nn.Linear(channels, 1)
        self.distance = nn.Parameter(torch.zeros(SIZE))
        rows, cols = np.divmod(np.arange(N), SIZE)
        dr, dc = np.abs(rows[:, None] - rows[None]), np.abs(cols[:, None] - cols[None])
        self.register_buffer("span", torch.as_tensor(np.maximum(dr, dc)))
        self.register_buffer("slides", torch.as_tensor((dr == 0) != (dc == 0)).reshape(-1))
        for layer in (self.start_bias, self.land_bias):
            nn.init.normal_(layer.weight, std=0.001)
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.start.weight, std=0.02)
        nn.init.normal_(self.land.weight, std=0.02)

    def forward(self, latent_pi):
        h = latent_pi.reshape(-1, self.channels, N).transpose(1, 2)
        scores = torch.matmul(self.start(h), self.land(h).transpose(1, 2)) * self.scale
        scores = scores + self.start_bias(h) + self.land_bias(h).transpose(1, 2) + self.distance[self.span]
        return scores.flatten(1).masked_fill(~self.slides, -1e8)


class OrbitValueHead(nn.Module):
    """
    Value from a few channels averaged over each group of squares that a rotation or
    reflection can swap (`orbit`: the group of every square). It knows where things
    are, up to symmetry, and cannot tell a position from its mirror image. An
    earlier head that averaged over the whole board lost that and judged worse.
    """

    def __init__(self, channels, orbit, squeeze=8, hidden=128):
        super().__init__()
        self.channels = channels
        groups = nn.functional.one_hot(orbit).float()
        self.register_buffer("share", (groups / groups.sum(dim=0)).T.contiguous())
        self.squeeze = nn.Linear(channels, squeeze)
        self.net = nn.Sequential(nn.Linear(squeeze * groups.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, latent_vf):
        h = latent_vf.reshape(-1, self.channels, N).transpose(1, 2)
        return self.net(torch.matmul(self.share, torch.relu(self.squeeze(h))).flatten(1))
