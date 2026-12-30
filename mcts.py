import math
import copy
import torch
import numpy as np

# The environment pays +/-10 for a win/loss, so the PPO value heads predict returns
# on roughly that scale. Search values are kept in [-1, 1]; network values are
# divided by this constant so they are comparable with terminal results.
VALUE_SCALE = 10.0


class Node:
    """
    One position in the search tree.

    `to_play` is the player to move in this position (0 = Attacker, 1 = Defender).
    `value()` is the mean result of the simulations through this node, measured
    from the point of view of `to_play`: +1 means the player to move is winning.
    """
    def __init__(self, prior, to_play):
        self.visit_count = 0
        self.to_play = to_play
        self.prior = prior
        self.value_sum = 0.0
        self.children = {}

    def expanded(self):
        return len(self.children) > 0

    def value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


def evaluate_state(model, obs, mask):
    """
    Returns (probs, value) for a MaskablePPO model: the masked policy distribution
    over all 14641 actions, and the value head's estimate for the player to move
    (on the environment's reward scale, see VALUE_SCALE).
    """
    # Ensure eval mode: BatchNorm (used by the ResNet extractor) must use running
    # stats, not batch stats, since MCTS evaluates a single state at a time.
    model.policy.set_training_mode(False)
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    mask_tensor = torch.tensor(mask, dtype=torch.bool).to(model.device)
    if mask_tensor.dim() == 1:
        mask_tensor = mask_tensor.unsqueeze(0)

    with torch.no_grad():
        features = model.policy.extract_features(obs_tensor)
        latent_pi, latent_vf = model.policy.mlp_extractor(features)

        value = model.policy.value_net(latent_vf).item()

        distribution = model.policy._get_action_dist_from_latent(latent_pi)

        if hasattr(distribution, "apply_masking"):
            distribution.apply_masking(mask_tensor)
            if hasattr(distribution.distribution, "probs"):
                probs = distribution.distribution.probs.cpu().numpy().squeeze()
            else:
                probs = torch.softmax(distribution.distribution.logits, dim=-1).cpu().numpy().squeeze()
        else:
            probs = torch.softmax(distribution.distribution.logits, dim=-1).cpu().numpy().squeeze()

    return probs, value


def terminal_value_for_mover(mover, info):
    """
    Result of a finished game from the point of view of the player who made the
    last move: +1 win, -1 loss, 0 draw. An invalid move is already recorded by the
    environment as a win for the other side.
    """
    if info.get("is_attacker_win", 0.0) == 1.0:
        return 1.0 if mover == 0 else -1.0
    if info.get("is_defender_win", 0.0) == 1.0:
        return 1.0 if mover == 1 else -1.0
    return 0.0


class MCTS:
    """
    PUCT search guided by the two PPO policies.

    The model of the player to move supplies move priors and a value estimate for
    each new position. Turns strictly alternate in HnefataflEnv, so a child node is
    always the opponent's position: a parent prefers children whose value (stored
    from the child's point of view) is LOW, and results flip sign at every level
    on the way back up the tree.

    `evaluate_fn(model, obs, mask) -> (probs, value)` can be replaced for testing;
    it defaults to `evaluate_state`.
    """
    def __init__(self, attacker_model, defender_model, c_puct=1.5, evaluate_fn=None):
        self.attacker_model = attacker_model
        self.defender_model = defender_model
        self.c_puct = c_puct
        self.evaluate_fn = evaluate_fn or evaluate_state

    def search(self, env, num_simulations):
        if num_simulations == 0:
            # Fallback to direct inference
            model = self.attacker_model if env.current_player == 0 else self.defender_model
            mask = env.unwrapped.valid_action_mask()
            action, _ = model.predict(env._get_obs(), action_masks=mask, deterministic=True)
            return action

        root = Node(0, env.current_player)
        self._expand(root, env)

        for _ in range(num_simulations):
            node = root
            sim_env = copy.deepcopy(env)
            search_path = [node]
            terminated = truncated = False
            mover = None
            info = {}

            # Selection: walk down the tree until we reach a position that has not
            # been expanded yet, or the game ends.
            while node.expanded() and not (terminated or truncated):
                action, node = self._select_child(node)
                mover = sim_env.current_player
                _, _, terminated, truncated, info = sim_env.step(action)
                search_path.append(node)

            if terminated or truncated:
                # The leaf belongs to the opponent of the player who just moved.
                value = -terminal_value_for_mover(mover, info)
            else:
                # Expansion and evaluation, from the leaf's player to move.
                value = self._expand(node, sim_env)

            self._backpropagate(search_path, value)

        # Return action with highest visit count
        best_action = max(root.children.items(), key=lambda item: item[1].visit_count)[0]
        return int(best_action)

    def _expand(self, node, env):
        """
        Adds one child per legal move and returns the network's value for the
        player to move in `env`, scaled into [-1, 1].
        """
        mask = env.unwrapped.valid_action_mask()
        model = self.attacker_model if env.current_player == 0 else self.defender_model
        probs, value = self.evaluate_fn(model, env._get_obs(), mask)

        for a in np.where(mask)[0]:
            # Turns alternate, so every child is a position with the other side to move.
            node.children[int(a)] = Node(float(probs[a]), 1 - env.current_player)

        return float(np.clip(value / VALUE_SCALE, -1.0, 1.0))

    def _select_child(self, node):
        best_score = -float('inf')
        best_action = -1
        best_child = None

        for action, child in node.children.items():
            score = self._ucb_score(node, child)
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child

    def _ucb_score(self, parent, child):
        prior_score = self.c_puct * child.prior * math.sqrt(max(1, parent.visit_count)) / (1 + child.visit_count)
        # child.value() is from the child's player to move, i.e. the parent's opponent,
        # so it is negated to get the value of this move for the parent.
        value_score = -child.value() if child.visit_count > 0 else 0.0
        return value_score + prior_score

    def _backpropagate(self, search_path, value):
        """
        `value` is from the point of view of the player to move at the last node of
        the path. Each step up the tree is the other player's position, so the sign
        flips at every level.
        """
        for node in reversed(search_path):
            node.visit_count += 1
            node.value_sum += value
            value = -value
