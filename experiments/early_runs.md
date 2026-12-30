# The first version: PPO, May to December 2026

This describes the older half of the project: the Gymnasium environment (`game.py`), the PPO training loop (`train.py`), and what came of it. The graph network and self-play that replaced it are in the [main README](../README.md) and the [experiment log](README.md). Commands are run from the top folder. Run folders (`runs/`) are not included.

## The environment

### Rules: a variant, not Copenhagen Hnefatafl

The starting layout is the standard 11x11 one (24 attackers, 12 defenders, king on the central throne), pieces move like rooks, only the king may land on the throne or a corner, and the defender wins when the king reaches a corner. The capture rules differ from Copenhagen Hnefatafl in ways that change the game:

| | This environment | Copenhagen Hnefatafl |
|---|---|---|
| Board edge | Hostile to every piece (`edge_is_anvil: true`). One enemy captures a piece standing on the edge. A defender can do this on its first move. | The edge is not hostile. |
| Moving between two enemies | The moving piece is removed, even if the same move would have completed a capture. | A piece may move between two enemies safely. |
| Capturing the king | Set by `king_capture_mode`. In `2_way_outside_throne`, used for the main runs, the king is captured like any other piece once it leaves the throne, including by a single attacker when it stands on the edge. In `4_way` it must be enclosed on four sides, and the edge counts as a side. | Four attackers, or three and the throne. The king cannot be captured against the edge. |
| The king in captures | Unarmed: it cannot capture and does not count as the second piece in a defender's capture. It does count as hostile when an attacker moves between it and a defender. | Armed: the king captures like a defender. |
| Shieldwall capture, edge forts, encirclement, repetition | Not implemented. | Part of the rules. |
| A player with no legal move | Loses (the environment forces an invalid move). | Loses. |
| Game length | Capped at 500 plies: a draw with the legacy reward, a defender win with `attacker_v2`. | No cap. |

The three switches (`king_capture_mode`, `edge_is_anvil`, `corner_is_anvil`) are set under `rule_config` in the YAML config. `search_balance.py` measured random-versus-random attacker win rates for all twelve combinations: 15 to 22% with `4_way` king capture and 53 to 57% with either two-way mode, which is why the later runs use `2_way_outside_throne`.

### Observation space

A `Dict` with:

* `board`: `Box(0, 3, shape=(11, 11), dtype=int8)`. `0` empty, `1` attacker, `2` defender, `3` king.
* `current_player`: `Discrete(2)`. `0` attacker to move, `1` defender to move.

### Action space

`Discrete(14641)`. A move from `(r1, c1)` to `(r2, c2)` is the index `r1 * 11**3 + c1 * 11**2 + r2 * 11 + c2`. `env.valid_action_mask()` returns the legal moves for the player to move, and training uses it to mask illegal actions.

### Rewards

Rewards are from the point of view of the player who just moved.

* Win `+10`, loss `-10`.
* Invalid move `-10`, and the game ends as a win for the other side. With action masking this only happens when a player has no legal move.
* `-0.01` per move.
* Shaping, chosen with `rule_config.reward_mode` (`sparse` turns it off; use it with `reward_shaping` in the training config, below):
  * `legacy` (default): `+0.2` per enemy piece captured, `-0.2` per own piece lost on the move, and `+0.1` to the defender when the king moves closer to a corner.
  * `attacker_v2`: `shaping_weight * (shaping_gamma * phi(after) - phi(before))` for the attacker and its negation for the defender, where `phi` combines how enclosed the king is, how far it is from a corner and how many defenders are gone. Reaching the 500-ply cap counts as a defender win. This is ordinary shaping and is not guaranteed to preserve optimal policies: each agent's training transition covers its own move and the opponent's reply, but it is only paid the term for its own move.

## Training

`train.py` creates two MaskablePPO models and alternates between them. While one learns, an `OpponentWrapper` plays the other side's moves using an opponent drawn from a pool: a random agent, the other side's current model, and its most recent checkpoints. Options include three feature extractors (`mlp`, `cnn`, `resnet`), Elo-weighted opponent sampling with deferral of the stronger side (`use_elo_ranking`), and MCTS for the opponent's moves (`opponent_mcts_sims`).

```bash
python train.py --config config.yaml
```

Each run writes `runs/run_<timestamp>/` with a copy of the config, TensorBoard logs and checkpoints every `checkpoint_frequency` iterations. Configs:

* `config.yaml`: ResNet extractor, `2_way_outside_throne` rules, legacy reward.
* `config_reward_v2.yaml`: the same with the `attacker_v2` reward and Elo balancing.
* `resume_config.yaml`: resumes from two checkpoints with Elo balancing.
* `test_config.yaml`: a one-iteration smoke test.
* `config_league.yaml`: the "spatial" network (board planes, conv policy head) with one-ply scripted opponents.
* `config_heuristic.yaml`: the two-ply heuristic player as an opponent, and potential-based shaping.
* `experiments/configs/`: every configuration of the hill climb, H3 to H12.

Options added in December 2026:

* `fixed_opponents`: the share of games against `random`, `scripted`, `scripted_soft`, `heuristic` and `heuristic_soft` players. The rest are self-play.
* `reward_shaping: {weight: w}`: potential-based shaping from `heuristics.attacker_potential`, paid between the learner's own turns, so it cannot change the best strategy (see `OpponentWrapper`).
* `network_architecture: spatial` or `transformer`, with `policy_kwargs.features_extractor_kwargs` `channels`, `blocks`, `block` (`res` or `axial`) and `rays` (line-of-sight input planes), and `policy_kwargs.destination_head` (score each move at its landing square as well as its start).
* `resume_*_model` with `fine_tune: {kl_start, kl_end, kl_decay_updates, critic_warmup_updates, policy_ramp_updates}`: fine-tune a pretrained model with a KL penalty to its starting policy, a critic-only warm-up and a ramped policy loss. The config's `ppo_hyperparams` now override those saved with a resumed model.

A warm start comes from `pretrain.py`:

```bash
# Imitate the heuristic player (records 3,000 games, then trains)
python pretrain.py --config experiments/configs/H8_best_arch.yaml --games 3000 --out pretrained_h8
# A DAgger round: games played by that network, labelled by the heuristic player
python pretrain.py --config experiments/configs/H9_dagger.yaml --student pretrained_h8/bc_ \
    --data pretrained_h8/positions.pkl --games 5000 --out pretrained_h9
python train.py --config experiments/configs/H9_dagger.yaml
```

## Results

### December 2026: the hill climb

![Hill climb: each step's score and the best so far](hillclimb.png)

The shaded steps on the right are the self-play network (`selfplay.py`), scored over 200 games with and without a 64-position look-ahead. The lower chart follows that network against a stronger opponent as it trains.

Every step was scored the same way (`experiments/evaluate.py`): the trained attacker and defender each play 40 games against fixed opponents, and the chart shows their average end-of-game reward (+10 win, 0 draw, −10 loss). On that scale 0 means as strong as the opponent. The heuristic player in `scripted.py` looks two plies ahead; the scripted player one.

| | Reward vs heuristic | Reward vs scripted | Attacker vs own defender |
|---|---|---|---|
| May baseline (H0) | −10.0 | −8.25 | 1 win, 39 losses |
| Heuristic opponents and shaping, from scratch (H3) | −10.0 | −10.0 | 15 wins, 1 draw, 24 losses |
| Imitation of the heuristic player (H5a) | −9.25 | −2.75 | 36 wins, 4 losses |
| Bigger line-aware network, imitation (H8a) | −6.0 | 0.0 | 26 wins, 1 draw, 13 losses |
| Plus DAgger (H9a) | −3.5 | 0.0 | 32 wins, 8 losses |
| Plus anchored RL fine-tuning (H11r, best final) | −2.63 | +2.0 | 25 wins, 15 losses |
| H11r re-scored on 100 games per match-up, new seeds | −1.85 | +2.3 | 62 wins, 5 draws, 33 losses |

What made the difference, the dead ends and the lessons are in [experiments/README.md](README.md), with an architecture study of ten networks in `experiments/arch_study.png`.

### May 2026: the original runs

All training was done over three days (28 to 30 May 2026) on a laptop. The main run, `run_20260529_190703`, used `config.yaml` for 340 iterations, about 2.8 million environment steps per side.

The table is the output of:

```bash
python eval_vs_random.py --run-dir runs/run_20260529_190703 --iters 5 100 200 340
```

Moves are sampled from the policies, 60 games per cell (300 for the baseline row), seed 0. Each cell is the trained side's win rate, then wins-draws-losses, then mean game length.

| Checkpoint | Attacker vs random defender | Defender vs random attacker | Attacker vs defender (attacker's result) |
|---|---|---|---|
| Random play on both sides | 45% (135-37-128), 270 plies | 43% (128-37-135), 270 plies | 45% (135-37-128), 270 plies |
| Iteration 5 | 52% (31-5-24), 270 plies | 50% (30-2-28), 210 plies | 45% (27-2-31), 237 plies |
| Iteration 100 | 58% (35-4-21), 248 plies | 98% (59-0-1), 38 plies | 5% (3-0-57), 59 plies |
| Iteration 200 | 45% (27-9-24), 253 plies | 100% (60-0-0), 37 plies | 5% (3-0-57), 59 plies |
| Iteration 340 | 57% (34-6-20), 274 plies | 97% (58-0-2), 42 plies | 0% (0-0-60), 37 plies |

What this shows:

* **The defender learned.** By iteration 100 it beats a random attacker 97 to 100% of the time, in about 40 plies instead of about 210.
* **The attacker did not.** Against a random defender it wins 45 to 58%, against 45% for random play. With 60 games per cell that is a small edge at most, and its games stay as long as random games. Against the trained defender it loses almost every game.
* **Illegal moves are not a factor.** No game between trained agents ended on an invalid move.

Two follow-up experiments on 30 May tried to help the attacker, and stopped early. Neither changed the picture:

| Run and checkpoint | Change | Attacker vs random defender | Defender vs random attacker | Attacker vs defender (attacker's result) |
|---|---|---|---|---|
| `run_20260530_075539`, iteration 25 | Resumed from iteration 340 with Elo balancing; only the attacker trained | 50% (30-11-19), 292 plies | 97% (58-0-2), 39 plies | 3% (2-0-58), 52 plies |
| `run_20260530_082948`, iteration 20 | Fresh run with the `attacker_v2` reward | 47% (28-10-22), 293 plies | 85% (51-0-9), 144 plies | 17% (10-0-50), 180 plies |

(Same script and settings, with `--run-dir runs/run_20260530_075539 --iters 25` and `--run-dir runs/run_20260530_082948 --iters 20`.)

The TensorBoard curves for the main run are misleading on this point. They show the attacker winning about 48% of its training games at the end. The likely reason is that this run kept every past defender checkpoint in the opponent pool, including the early, weak ones (pool pruning was added afterwards). Head to head against recent defenders the attacker loses nearly every game.

Why the attacker fails to learn is an open question. Untested candidates: the board is fed to the network as a single integer channel rather than one-hot planes, the policy is one flat 14,641-way output rather than "which piece" and "where to", and the edge-capture rule may make the attacker's opening position too fragile to learn from.

## Evaluation and other tools

```bash
# Checkpoint-versus-random table for any run
python eval_vs_random.py --run-dir runs/<run> --iters 5 50 100

# Elo tournament over every checkpoint under runs/ (writes elo_state.json and a CSV).
# Moves are sampled from the policies; add --greedy for each agent's most likely move.
python eval_elo.py --historical --mode random --random-games 2000

# Replay GIF of one game between two checkpoints
python visualiser.py --attacker runs/<run>/models/ppo_attacker_iter_340 \
    --defender runs/<run>/models/ppo_defender_iter_340 --out replay.gif

# Play against a checkpoint in the terminal (rules are read from --config, default config.yaml)
python play.py --play_as attacker --model_path runs/<run>/models/ppo_defender_iter_340

# Play in a window. Opponents come from elo_state.json; without it you play a random opponent.
# The opponent searches with MCTS by default (--mcts_sims 50; 0 plays its policy directly).
python play_gui.py
```

All but the last need checkpoints, so they only work after a training run. In the window, click one of your pieces to see where it can go, then click a marked square; Esc returns to the menu.

## Known limitations

* The May runs' attacker did not learn (see [Results](#results)). The December agents learned mostly by imitating the hand-written heuristic player. They are still weaker than it, and RL on top added little.
* Elo ratings from `eval_elo.py` are rough. Attackers only ever play defenders, so the ratings mix skill with game balance, and the random agents are not held fixed as anchors. The two `elo_ranking*.csv` files are its output from 29 and 30 May 2026, when it still played each agent's most likely move, so repeated games between two trained agents were identical; the second file also rates checkpoints trained under `4_way` rules on the `2_way_outside_throne` rule set. The script now samples moves by default, but the tables have not been regenerated.
* `mcts.py` had a sign error until the clean-up in December 2026: it preferred moves that were good for the opponent. The short runs that used MCTS opponents (29 May) used the broken search. No training run has used the fixed version.
* In `play_gui.py`, the search needs a policy for the human's side as well as the opponent's. The best-ranked checkpoint of the human's role stands in for it, so the opponent's search assumes you play like that checkpoint.
* Config copies saved in run folders before December 2026 contain Python object tags and cannot be reloaded with `yaml.safe_load`. New runs save plain YAML.
* Replay GIFs saved by the May 2026 training runs were rendered under the visualiser's default rules rather than the run's rules. `assets/replay_iter_340.gif` was regenerated with the correct rules.
