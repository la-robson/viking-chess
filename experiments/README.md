# Hill climb: making the attacker and defender evenly matched

A log of every change tried to get both sides to learn, in order, with the result of each. Numbers come from `experiments/evaluate.py` and are stored in `experiments/results.csv`.

![The hill climb: each step's score against the heuristic player and the best so far (top), and the self-play network against the strongest hand-written player as it trains (bottom)](hillclimb.png)

## Summary

**Part two, self-play (22 to 23 December 2026).** A graph network of 217,000 weights that respects the board's symmetry, warm-started from a copy of the hand-written player, played 637,877 games against itself in about 12 hours, under many rule sets at once. Training stopped on 23 December at 22:12.

* **Where it ended.** The newest version, `models/S9_round695.pt`, beats the strongest hand-written player 99 to 1 under the historical rules and 100 to 0 under the Copenhagen rules with 64 positions of search. On the self-play scale it is about 1,300 to 1,700 points above where self-play began. It was still improving under the Copenhagen rules; under the historical rules the rating has been flat since about round 420.
* **What helped:** the graph network, shallower searches for the training targets (S4), stopping decided games (S9), and above all more games. Trying every move now and then (S8) cost nothing and leaves fewer blind spots.
* **What did not:** deeper searches (S3), a deeper network (S5), a lower learning rate (S6), handicap games (S7), a wider network (S10).
* **What it found:** edge forts and boxing the king in under the Copenhagen rules, and that the reconstructed historical game leans heavily towards the attackers unless they start with 21 pieces.
* **What is not known:** how it does against strong people or other programs. How it copes with other styles of play is in "Different opponents".

**Part one.** Run overnight on 20 to 21 December 2026 on a MacBook (M5), about 10 hours in all.

* **Where it started.** Every earlier run lost all of its games against the heuristic player (reward −10, the floor). The trained attacker played a king-capturing move in only 2% of the positions where one was available, no more often than a random player.
* **Where it ended.** The best agents score about **−2.6 to −3.5** against the heuristic player: each side wins or draws roughly a third of its games against it. Against the one-ply scripted player they score **+2 to +3**, winning most games. The best final checkpoint, H11r, scored **−1.85** against the heuristic player and +2.3 against the scripted player when re-scored on 100 games per match-up with new seeds (`experiments/confirm.csv`). Its attacker scored 0.43 and its defender 0.39 against the heuristic player, and head to head it went 62 attacker wins, 5 draws, 33 defender wins. A replay of its attacker against its defender is in `experiments/replay_best.gif`.
* **Balance.** The trained attacker now beats its own defender about 60 to 75% of the time (H0: 3%). Two equal heuristic players give the attacker a score of 0.38 (see the correction below), so most trained pairs are lopsided towards the attacker. H12a came closest with 0.51. **The defender is the weak side.** Over 220 games against the heuristic player, H11r's attacker scores 0.41, level with par (0.38), and its defender 0.44, well below par (0.62).

What helped, in order of effect:

1. **Starting from imitation** (`pretrain.py`). Copying the heuristic player before any RL was the first step off the floor (H5a), and imitation produced most of the later gains too.
2. **A bigger, line-aware network** (architecture study). ResNet 64x6 with "ray" input planes, which give each square the first piece along each of its four lines, plus a policy head that also looks at a move's landing square. The 48x4 network used before was underfitting. This took the warm start from −9.25 to −6.0 (H5a to H8a).
3. **DAgger.** Letting the network play and labelling the positions it reached with the heuristic player's move took the warm start from −6.0 to −3.5 (H8a to H9a). A second round added little against the heuristic player.
4. **Keeping RL close to the warm start.** Plain PPO fine-tuning flattened the policy and wiped out the imitation (H5, H6). A KL penalty to the starting policy, a critic-only warm-up, a ramped policy loss and no entropy bonus kept it (H7 onwards). With them, RL roughly held the warm start and sometimes added up to about 2 (H8: −6.0 to −4.1).

What did not help:

* **The two original ideas on their own.** From a random network, neither the heuristic opponents nor the potential-based reward shaping, nor both, got off the floor in 100 iterations (H3, H3a, H3b). They were used throughout the later steps, but the starting point mattered more.
* **Axial (row and column) blocks and a small transformer**: no better than convolutions plus ray inputs.
* **A KL weight held at 1.0 instead of decaying** (H13): no clear difference.

Lessons:

* **20-game checks are too noisy to act on.** A score can move by about ±2 by chance alone. Twice in the night a 20-game trend looked real and was not (H8's "decline", the late "−0.25" readings). Decide on 40 games or more.
* **Repeat runs differ.** H11 and its exact repeat H11r ended 2.2 apart (−4.87 and −2.63). Single-run differences of that size between steps are not evidence on their own.
* **The original code had a crash** at iteration 110 when the opponent pool pruned an opponent mid-game. It is fixed and tested.

## The yardstick

Every step is scored the same way, whatever reward it trained on:

* **Game reward against the heuristic player** (the headline number). The trained attacker and defender each play 40 games against the two-ply heuristic player in `scripted.py`, and we average the end-of-game reward they earn: +10 for a win, 0 for a draw, −10 for a loss. Shaping terms are ignored, so runs with different reward functions are comparable. Range −10 to +10. A side exactly as strong as the heuristic player would score about 0.
* **Game reward against the scripted player**: the same against the weaker one-ply player.
* **Head to head**: the trained attacker against the trained defender, 40 games. For a balanced pair the attacker's score should be near what two heuristic players get against each other: 0.38 (1,000 games: 277 attacker wins, 201 draws, 522 defender wins). Earlier versions of this page said 0.54, from only 40 games.

Rules throughout: `2_way_outside_throne`, edge and corners hostile (the rules of the main runs).

Runs are limited by wall-clock time (`--max-minutes`), not by a number of iterations. On 20 December all runs were paused from 22:15 to 22:27 while the laptop was on battery. That cost H3, H3a, H3b, H4 and H5 about 12 minutes of their budgets equally. Runs also share the laptop, so the iteration count each reached is given with its result.

### Why the rules were not changed

Two copies of the heuristic player played 1,000 games under each of the twelve rule combinations (`experiments/rules_balance.py`, results in `rules_balance.csv`). Under the rules used here the attacker scores **0.38 ± 0.03**: the defender has a real advantage at this level of play. No other combination is fairer. The best is 0.40, within the margin; making the edge harmless drops the attacker to 0.07 to 0.21, and `4_way` king capture to 0.01 to 0.17.

**Correction, 22 December.** This section used to say the rules were close to even (40% attacker wins, 32% defender wins, 28% draws). That came from 40 games and was wrong. The Python players were re-run and agree with the new figure (0.38 ± 0.08 over 128 games). It does not change any score in the table, but it changes how to read them: an even head to head (0.5) means the attacker is stronger than its defender, and "level with the heuristic player" is 0.38 as attacker and 0.62 as defender.

## Steps

| Step | Change | Run | Reward vs heuristic | Reward vs scripted | Attacker score vs own defender | Kept? |
|---|---|---|---|---|---|---|
| H0 | May baseline: flat ResNet policy, legacy shaping, self-play plus random opponent, 340 iterations (2.8M moves per side) | `run_20260529_190703` | −10.0 | −8.25 | 0.03 (1 win, 39 losses) | baseline |
| H1 | Spatial network: board as planes, conv policy head; self-play plus random; legacy shaping; 59 iterations (0.48M) | `run_20261219_180600` | −10.0 | −10.0 | 0.38 (15 wins, 25 losses) | no |
| H2 | H1 plus one-ply scripted opponents in half the games; 50 iterations (0.41M) | `run_20261219_180557` | −10.0 | −10.0 | 0.39 (15 wins, 1 draw, 24 losses) | no |
| H2b | H2 with the old flat ResNet policy; 49 iterations (0.40M) | `run_20261219_180604` | −10.0 | −10.0 | 0.08 (3 wins, 37 losses) | no |
| H3 | Heuristic opponents (two-ply player) plus potential-based shaping from a hand-written evaluation; 98 iterations (0.80M moves per side) | `run_20261220_214409` | −10.0 | −10.0 | 0.39 (15 wins, 1 draw, 24 losses) | no |
| H3a | Ablation: heuristic opponents only, no shaping; 98 iterations | `run_20261220_214411` | −10.0 | −10.0 | 0.29 (11 wins, 1 draw, 28 losses) | no |
| H3b | Ablation: shaping only, self-play plus random; 110 iterations (crashed, see below) | `run_20261220_214413` | −10.0 | −9.75 | 0.29 (11 wins, 1 draw, 28 losses) | no |
| H4 | H3 plus the destination-aware policy head, from scratch (stopped at iteration 30 to make room for H7) | `run_20261220_215831` | −10.0 | −10.0 | 0.44 (17 wins, 1 draw, 22 losses) | no |
| H5a | Imitation only: the H4 network trained by supervised learning to copy the heuristic player, no RL | `pretrained/` | −9.25 | −2.75 | 0.90 (36 wins, 4 losses) | yes, as a starting point |
| H5 | H5a, then RL as in H4 (heuristic opponents and shaping); stopped at iteration 20 | `run_20261220_221423` | −10.0 | −9.0 | 0.50 (20 wins, 20 losses) | no |
| H6 | H5 with gentle fine-tuning: learning rate 5e-5, clip 0.1, entropy bonus 0.001, 2 epochs per update; stopped at iteration 50 | `run_20261220_224122` | −8.75 | −6.50 | 0.75 (30 wins, 0 draws, 10 losses) | no |
| H7 | H6 plus a KL penalty to the warm-start policy (weight 1.0 falling to 0.05 over 80 updates), 3 critic-only warm-up updates, policy loss ramped in over 5; 110 iterations (crashed on the pool bug just before its time limit) | `run_20261220_224747` | −5.37 | −6.00 | 0.85 (34 wins, 0 draws, 6 losses) | yes: the anchor carried forward |
| H8a | Imitation only with the best network from the architecture study (ResNet 64x6 + rays + destination head), 8 epochs | `pretrained_h8/` | −6.0 | 0.0 | 0.66 (26 wins, 1 draw, 13 losses) | yes, as a starting point |
| H8 | H8a, then fine-tuned as in H7 with no entropy bonus and a KL floor of 0.1 (stopped at iteration 100) | `run_20261220_234941` (iterations 1 to 10), then `run_20261221_001617` | −4.13 | +0.50 | 0.76 (30 wins, 1 draw, 9 losses) | yes: RL improved on its warm start (−6.0) |
| H9a | Imitation only, as H8a but trained on the original positions plus 281,779 DAgger positions: H8a's own games, labelled by the heuristic player | `pretrained_h9/` | −3.5 | 0.0 | 0.80 (32 wins, 8 losses) | yes, as a starting point |
| H9 | H9a, then fine-tuned as in H8; 192 iterations | `run_20261221_002819` | −3.12 | +2.75 | 0.71 (28 wins, 1 draw, 11 losses) | about level with its warm start (−3.5) |
| H10 | H8 with 70% of games against fixed opponents (35% heuristic, 25% noisy heuristic, 10% scripted) instead of 50%, from the H8a warm start (stopped at iteration 80) | `run_20261221_002021` | −5.75 | +1.50 | 0.75 (30 wins, 0 draws, 10 losses) | no |
| H11a | Imitation only, second DAgger round: 5,000 more games by the H9a network (328,568 positions), labelled by the heuristic player, added to all earlier positions (759,965 in all) | `pretrained_h11/` | −3.76 | +2.75 | 0.74 (29 wins, 1 draw, 10 losses) | yes, as a starting point |
| H11 | H11a, then fine-tuned as in H8; 162 iterations | `run_20261221_012407` | −4.87 | +2.75 | 0.75 (30 wins, 0 draws, 10 losses) | no: below its warm start (−3.76) |
| H11r | An exact repeat of H11 (different random draws), to measure how much of a run's result is chance; 100 iterations | `run_20261221_032031` | −2.63 | +2.00 | 0.62 (25 wins, 0 draws, 15 losses) | best final checkpoint; 1.1 above its warm start |
| H12a | Imitation only with a bigger network (ResNet 96x8 + rays) on all 759,965 positions, 4 epochs | `pretrained_h12/` | −3.5 | +2.5 | 0.51 (19 wins, 3 draws, 18 losses) | yes, as a starting point |
| H12 | H12a, then fine-tuned as in H8; 96 iterations | `run_20261221_021008` | −3.12 | +3.00 | 0.70 (28 wins, 0 draws, 12 losses) | about level with its warm start (−3.5) |
| H13 | H11 with the KL weight held at 1.0 instead of decaying to 0.1; 106 iterations | `run_20261221_031037` | −3.13 | +1.50 | 0.61 (23 wins, 3 draws, 14 losses) | slightly above its warm start (−3.76) |
| **H14a** | Imitation only, symmetric graph network (`graph_net.py`, 154k parameters) on the same 759,965 positions, 4 epochs | `pretrained_h14/` | **−1.51** | **+4.75** | 0.46 (16 wins, 5 draws, 19 losses) | level with the best (H11r) without any RL; −2.15 ± 0.9 over 200 games a side |

## Notes on each step

### H0 to H2: before this hill climb

H0 is the run in the main README. The defender learned to reach a corner against weak play; the attacker never beat random play by much. Re-measured with the yardstick, *neither* side had learned the basic tactics. When a king-capturing move was available, the trained attacker played it in 2% of positions, about as often as a random player.

H1 to H2b are the three short runs started on 19 December after the clean-up and never evaluated until now.

Result: every one of them loses all 80 games against the heuristic player, the floor of the yardstick (−10). Against the weaker one-ply scripted player only H0's defender wins anything (7 of 40). The spatial runs H1 and H2 are better balanced head to head (attacker score about 0.38) only because both sides are weak; neither beats the scripted player once. So the starting point of the climb is −10.

### H3: heuristic opponents and heuristic reward

Two changes, both from the request to use scripted adversaries and a heuristic reward instead of only the end-of-game result:

* **A stronger scripted opponent.** `HeuristicAgent` in `scripted.py` looks two plies ahead. It takes a win when there is one, never leaves the opponent a winning reply if it can avoid it, and otherwise plays the move that scores best under the evaluation below. It is the first opponent that punishes both of the blunders the agents make. A fast threat finder (`heuristics.winning_moves`) makes it cheap enough to train against: about 7 ms a move, and it agrees with trying every legal move on all 40,270 positions checked.
* **Potential-based shaping.** `heuristics.attacker_potential` scores a position from material, the king's room to move, its two-move escape routes, an open line to a corner, and how many of its sides are held by attackers. The training wrapper pays `weight × (γ·Φ(next) − Φ(now))` per move, with Φ measured between the learner's own turns and set to 0 when the game ends. Summed over a game these terms cancel out, so they cannot change which strategy is best (Ng, Harada and Russell, 1999). They only tell the learner sooner whether a move helped. The earlier `attacker_v2` shaping did not have this property, because it paid the learner only for its own half of each move.

Config: `config_heuristic.yaml`. The two ablations, which turn off one change each, are in `experiments/configs/`.

### Side experiment: can the policy head see a winning move?

The trained attackers almost never played a king capture when one was on the board. One suspect is the spatial policy head: it scores a move from the features at its *start* square, but what makes a move good (landing next to the king, closing a line to a corner) is visible around its *destination*, up to ten squares away.

A quick test without RL: record 14,871 positions from heuristic-vs-heuristic games (`HeuristicAgent` with some random moves for variety), then train each head by supervised learning to copy the heuristic player's move. Same tower (48 channels, 4 blocks), 2,000 steps of batch 256, 4,000 held-out positions, 64 of which have a winning move.

| Policy head | Agreement with the heuristic move | Winning move chosen, when one exists |
|---|---|---|
| Start square only (current) | 41 to 43% | at best 34 of 64 |
| Start plus destination square (`destination_head: true`) | 45 to 46% | at best 49 of 64 |

Both overfit this small dataset after about 1,000 steps, but the destination head is clearly better at the moves that matter. It adds a second set of 40 move planes, read at the landing square and added to the first (`SpatialActionHead(use_destination=True)`).

### H5a and H5: warm start by imitation

Every RL run so far stayed on the floor: from a random network, PPO has to find even one-move wins by chance, and the heuristic opponent punishes every slip. So H5 starts from a network that already plays like the heuristic player.

`pretrain.py` recorded 3,000 games between heuristic players (each side playing a random move 0, 10, 30 or 50% of the time, for variety: 154,618 positions in 8.5 minutes), then trained the H4 network for 6 epochs to predict the heuristic player's own choice in each position. The value head learned the return the learner would see in training: the result, discounted by the learner's moves still to come, minus the shaping weight times the position's potential. On 5,000 held-out positions it picks the heuristic player's move 49.5% of the time. The ceiling is below 100% because the heuristic breaks near-ties at random.

**H5a**, the copied policy on its own, is the first step off the floor. It wins almost every game against random play and over a third against the scripted player (reward −2.75 against the scripted player, up from −8.25). Against the heuristic player it still loses nearly every game (−9.25). The heuristic checks every reply before it moves, and a network that only learned to imitate its choices cannot do that reliably. Head to head, its attacker beats its own defender 36 to 4.

**H5** continues from H5a with RL against the H4 opponent mix and shaping, to see whether it can learn the safety checks the imitation misses.

An early check of H5 at iteration 10 (20 games per match-up, in `experiments/interim.csv`) showed RL *undoing* the imitation. Against the scripted player the attacker's score fell from 0.38 to 0.15 and the defender's from 0.35 to 0.05. Fine-tuning an imitation-trained policy with the from-scratch PPO settings (learning rate 3e-4, clip 0.2, entropy bonus 0.01, 4 epochs) is known to do this: the first updates, driven by a value function that is still settling, are large enough to wreck the policy.

### H6: gentle fine-tuning

H6 is H5 with smaller steps: learning rate 5e-5, clip range 0.1, entropy bonus 0.001 and 2 epochs per update. It needed a fix in `train.py`. Until now a resumed model kept the hyperparameters it was saved with, so the config's PPO settings were silently ignored on resume. They are now applied.

### H7: anchoring to the warm start

Suggested during the climb: keep the warm start from being forgotten with a KL penalty, and ramp the losses. Implemented in `HybridMaskablePPO` (`train.py`) and switched on by a `fine_tune` block in the config:

* **KL anchor.** A frozen copy of the starting policy is kept, and the loss gains β·KL(π_start ‖ π) over the legal moves of each position in the batch. This is the same idea as the KL penalty to a reference model in RLHF, or "kickstarting". β falls linearly from 1.0 to 0.05 over the first 80 updates (one update per rollout of 8,192 moves): held close at first, free to improve later, but never completely unanchored.
* **Critic warm-up.** The value head was pretrained on a rough estimate of the training return. For the first 3 updates only the value head learns, with its own optimiser, while the policy and the shared features stay fixed. That way the advantages that steer the policy come from a value function fitted to this run's actual returns.
* **Policy ramp.** After the warm-up, the weight on the PPO policy loss and entropy bonus rises from 0 to 1 over 5 updates.

Unit tests in `test_heuristics.py` check the schedule, that warm-up leaves the policy untouched, that the KL is zero at the start and grows as the policy moves, and that the anchor is not saved with the model.

H4 was stopped at iteration 30 to keep the laptop at no more than about one training run per two cores. Its result is from that checkpoint.

### Why fine-tuning lost the warm start

Checkpoints compared with the warm-start policy on 3,000 held-out positions (`KL` is KL(π_start ‖ π) averaged over positions; "copies" is how often the top move is the heuristic player's):

| Policy | KL from start | Copies (attacker / defender) | Entropy (attacker / defender) | Reward vs scripted (20 games) |
|---|---|---|---|---|
| H5a, the warm start | 0 | 0.53 / 0.50 | 1.81 / 1.77 | −2.75 (40 games) |
| H5, iteration 10 | 1.40 | 0.28 / 0.23 | 2.65 / 2.75 | −8.0 |
| H5, iteration 20 | 2.02 / 1.86 | 0.17 / 0.14 | 3.57 / 3.19 | −8.5 |
| H6, iteration 10 | 0.26 / 0.30 | 0.49 / 0.45 | 2.08 / 2.36 | −8.5 |
| H7, iteration 10 | 0.09 / 0.10 | 0.51 / 0.47 | 1.94 / 1.96 | −5.0 |

The policies did not learn a different strategy. They became *flatter*: entropy rises and the share of the heuristic's moves falls. A slightly higher chance of a careless move on each of a hundred moves loses many more games. H6's smaller learning rate slowed the drift but did not stop it. H7's KL anchor held it to about a tenth of H5's and kept more of the warm start's strength. H5 was stopped at iteration 20 to free a core for the architecture study.

### Architecture study: is the network the right size and shape?

`experiments/arch_study.py` trains each candidate by supervised learning to copy the heuristic player. All use the same 150,000 recorded positions, 4 epochs and the same optimiser, all with the destination head. It reports on 5,000 held-out positions. This tests capacity and inductive bias without the noise of RL. Full numbers are in `experiments/arch_study.csv` and the chart in `experiments/arch_study.png`.

| Network | Parameters | Copies the heuristic move | Train minus held-out | Winning move found | Value MSE | CPU ms per move |
|---|---|---|---|---|---|---|
| ResNet 32x2 | 104k | 42.5% | −0.7 | 86% | 59.2 | 0.5 |
| ResNet 48x4 (H4 to H7) | 236k | 48.3% | 2.0 | 93% | 50.3 | 0.8 |
| ResNet 64x6 | 515k | 50.6% | 2.7 | 93% | 42.6 | 1.3 |
| ResNet 96x8 | 1,406k | 50.8% | 4.1 | 95% | 36.8 | 1.9 |
| ResNet 48x4 + rays | 246k | 50.2% | 1.7 | 90% | 48.1 | 1.9 |
| Axial 48x4 | 209k | 47.5% | 1.6 | 92% | 52.4 | 1.1 |
| Axial 48x4 + rays | 219k | 49.9% | 2.4 | 89% | 49.7 | 1.4 |
| Axial 64x6 + rays | 426k | 51.4% | 2.8 | 94% | 42.9 | 2.0 |
| Transformer 64x4 + rays | 230k | 47.7% | 0.7 | 88% | 56.3 | 1.5 |
| **ResNet 64x6 + rays** | 529k | **51.9%** | 2.1 | 93% | 45.6 | 1.6 |

The candidates:

* **ResNet** is the existing spatial tower of residual 3x3 convolution blocks (channels x blocks).
* **Rays** are topology-aware input planes (`train.ray_planes`). Pieces slide like rooks, so for every square and each of the four directions they record the first thing met (attacker, defender, king, empty corner or throne, edge) and how far away it is: 24 planes.
* **Axial** blocks (`AxialResBlock`) add learned mixing along each whole row and column to every residual block, so one layer can see a whole line.
* **Transformer** is self-attention over the 121 squares with learned position embeddings (`HnefataflTransformer`).

What it shows:

* **The H4 to H7 network was too small.** Held-out agreement rises from 48% to 51% going from 48x4 to 64x6, and the train-minus-held-out gap stays at 2 to 4 points: underfitting, not overfitting. Beyond 64x6, more size mainly improves the value head.
* **Topology helps through the inputs, not the blocks.** Ray planes add about 2 points at either size. Axial blocks on their own do not beat plain convolutions; with rays they are about as good as ResNet with rays, but slower.
* **The transformer is weakest** for its size: 121 tokens and 150k positions are not enough for attention to beat convolutions plus ray features.
* The ceiling is below 100% because the heuristic player breaks near-ties at random, so many positions have more than one "right" answer.

H8 uses ResNet 64x6 with rays: the best agreement, little overfitting, and 1.6 ms a move, which keeps RL games fast.

### H8a: the better network, imitation only

Trained with `pretrain.py` on the same positions for 8 epochs: 52.4% held-out agreement and value MSE 23.8 (H5a: 49.5% and 44.9). Before any RL it is the biggest step of the climb:

* reward against the heuristic player **−6.0** (H5a: −9.25); its attacker scores 0.275 against the heuristic defender;
* reward against the scripted player **0.0** (H5a: −2.75), so it is as strong as the one-ply player on average, and its defender scores 0.75 there;
* head to head 26 attacker wins, 1 draw, 13 defender wins, an attacker score of 0.66. Two heuristic players give 0.38, so both are lopsided towards the attacker, but less so than H5a's 0.90.

### H9: DAgger

H8a showed that imitation quality matters most. A network trained only on heuristic-vs-heuristic games has never seen the positions its own mistakes lead to, so one error tends to lead to more (compounding error; Ross, Gordon and Bagnell, 2011). DAgger fixes this by letting the trained network play and asking the expert what it should have done. `pretrain.py --student pretrained_h8/bc_` plays 5,000 games in which each side is the H8a network three times in four (otherwise a noisy heuristic player). Every position reached is labelled with the heuristic player's move. Those positions are added to the original ones, and the network is trained again from scratch for 8 epochs.

### H3 results: the two ideas on their own

From a random network, after about 100 iterations (0.8M moves per side), neither heuristic opponents (H3a), nor potential-based shaping (H3b), nor both together (H3) moved the trained agents off the floor. All lose every game to the heuristic player and almost every game to the scripted player. Both ideas only paid off once the network started from imitation (H5a onwards). From scratch, PPO with 14,641 possible actions and a reward that arrives only when a game is won does not find the tactics in this budget, however the reward is shaped.

### A crash in the original training code

H3b crashed at iteration 110 with `KeyError: 'attacker_iter_10'`. At each checkpoint, `OpponentPool.prune_historical` removes the oldest checkpoint once there are more than `max_pool_per_role` (10). A game still being played against that opponent then fails when it ends and updates ratings. Runs with checkpoints every 10 iterations hit this at iteration 110, so the May runs never reached it. `get_elo` and `update_elo` now tolerate a pruned name (test: `test_rating_update_survives_a_pruned_opponent`).

H8 was started before the fix and would have crashed at about 03:55. It was restarted at 00:16 from its iteration-10 checkpoint with the fixed code (`experiments/configs/H8_continue.yaml`). The KL anchor stays on the H8a warm start (new `fine_tune` options `anchor_attacker_model`, `anchor_defender_model`) and the schedule continues from update 10 (`start_update`). Iteration *n* of `run_20261221_001617` is iteration *n* + 10 of H8.

**H9a result.** The 5,000 DAgger games gave 281,779 new positions in 17 minutes (431,397 with the originals). After 8 epochs the network copies the heuristic move in 55.1% of held-out positions (H8a: 52.4%). Against the heuristic player it scores **−3.5** (H8a: −6.0); its attacker scores 0.34 and its defender 0.31. Learning to recover from its own mistakes was worth more than any RL step so far. Head to head it is less balanced (attacker score 0.80): the attacker gained more from DAgger than the defender.

**H11a, a second DAgger round.** Games by the H9a network added 328,568 positions. The network copies the heuristic move in 56.0% of held-out positions (H9a: 55.1%). Against the heuristic player it scores −3.76, the same as H9a within the noise of 40 games a side. Against the scripted player it improves to +2.75 (H9a: 0.0), and it is a little more balanced head to head (0.74). Returns from DAgger are diminishing for the headline measure.

**H12a, a bigger network on all the data.** The architecture study found that bigger networks mostly lacked data; with 760k positions from three rounds there is more. The ResNet 96x8 with rays (1.4M parameters) trained for 4 epochs (36 minutes) copies the heuristic move in 56.2% of held-out positions. It scores −3.5 against the heuristic player (equal best with H9a) and +2.5 against the scripted player. It is the most balanced pair so far: 19 attacker wins, 3 draws and 18 defender wins head to head, an attacker score of 0.51 (two heuristic players: 0.38).

### H13: keeping the anchor strong

The early checks (20 games a side, in `experiments/interim.csv`) showed H8 falling steadily as its KL weight decayed: −4.0 against the heuristic player at iteration 10, −4.75 at 40, −5.5 at 70 and −6.25 at 100, by which point it was below its warm start. H10 fell the same way (−4.5, −5.0, −6.25). The policies were not getting more random this time: entropy stayed flat and the KL from the start grew only from about 0.15 to 0.25. But each step away from the imitation policy cost more against the heuristic player than self-play gained. H8 and H10 were stopped at 03:10 and scored at their latest checkpoints. That is a departure from the "last checkpoint at the time limit" rule, made because of this trend. H13 starts from H11a with the KL weight held at 1.0 for the whole run, to test whether a strong anchor keeps the gains without the decline.

**Correction after the full scoring.** On 40 games a side, H8 at iteration 100 scores −4.13 against the heuristic player: better than its warm start (−6.0) and close to its best early check. H10 scores −5.75, about level with its warm start. The decline seen in the 20-game checks was mostly noise. With 20 games a side, a reward can move by about ±2 by chance alone, and the four H8 checks spanned −4.0 to −6.25. Stopping H8 and H10 was premature on that evidence. The lesson for the rest of the climb: decide only on 40-game scores or on trends larger than ±2.

## 22 December: tools for the next climb

* **A C engine** (`engine.c`). The heuristic player took 10.8 ms a move and was most of the cost of training against it. The C version plays the same moves in 0.027 ms, and games against it went from 65 to 3,304 steps a second. It agrees with `game.py` on every move, capture, result and score checked, under all twelve rule sets.
* **Model loading** went from 25 seconds to 1.4. The library was initialising a 113-million-weight layer that the policy then threw away.
* **Larger samples** (`experiments/compare.py`, `rules_balance.py`) give a 95% margin with every score. They overturned the claim that the rules are close to even (see "Why the rules were not changed").
* **Where the gap is.** Over 220 games the H11r attacker is level with the heuristic player (0.41, par 0.38) and the defender is not (0.44, par 0.62).
* **Sharper move choice** (H11r, 120 games per match-up). Sampling from the policy at temperature 1, 0.5 and 0.25 gives −1.25, −1.83 and −1.04 against the heuristic player, each ± 1.1 to 1.2: no measurable difference in strength. Head to head the attacker's score falls from 0.64 to 0.56 to 0.48 (± 0.08): careless moves cost the defender more.
* **A deeper teacher does not follow for free.** Searching the hand-written evaluation one move deeper makes a better attacker (0.56 against the heuristic defender, 100 games) but a much worse defender (it scores 0.13 where 0.62 is par). The evaluation, not the depth, is the limit.

# Part two: self-play, across rule sets

## Why the rules changed (22 December)

The phone game (`phone/`) and the training code had drifted apart. On the phone the king helps to capture, a piece may step between two enemies safely, nothing but the king crosses the throne, a king beside the throne must be held on all sides, and the edge captures only the king. Games played on the phone could not teach a network trained on other rules. The Python game, the C engine and the phone's own JavaScript now agree on both rule sets, move for move (`test_engine.py`).

Hand-written players of increasing depth met under both sets (60 games a cell, only 4 to 8 for the deepest player, so its cells are rough). Attacker's score when both sides look equally far ahead:

| | Training rules | Phone rules |
|---|---|---|
| Heuristic player against itself | 0.42 | 0.73 |
| Phone's Hard player (two moves deep) against itself | 0.17 | 0.88 |
| Three moves deep against itself | 0.00 | 0.88 |

Neither is even: better play favours the defender under the training rules and the attacker under the phone's. Hand-written players carry their author's bias, so the real balance is for self-play to find out.

### What the historical rules are

Neither of those rule sets turned out to be historical. The board edge helps to capture in both, which no source supports. The sources, read on 22 December:

* **No complete rules for the 11x11 game survive.** The fullest ones written down while a tafl game was still played are Linnaeus's 1732 notes on Tablut, the 9x9 Sami game ([Ashton 2010](https://jemne.org/issues/13/ashton.php)). A Welsh paragraph of 1587 describes an 11x11 game, but the page is damaged just where it says how the king wins.
* Linnaeus: the king is caught by two attackers like any piece, by three beside the throne and by four on it, and wins at the edge. That the two-attacker rule applies to the king is Ashton's reading of the Latin; the first English translation said the opposite, which gives a game Ashton calls badly unbalanced towards the defenders.
* Copenhagen Hnefatafl ([rules](https://aagenielsen.dk/copenhagen_rules.php)) is the modern tournament game: corner escape, a king held on all four sides, shieldwall captures and edge forts.

`rules.py` holds both as `HISTORICAL` and `COPENHAGEN`, with the uncertain points listed. The Python game and the C engine implement them separately and agree on every position tested, including set-up shieldwalls, forts, rings and king captures.

**Part two trains one network on many rule sets at once.** The network is told the rules of each game, and a quarter of its games use made-up rule sets, so that it learns what each rule does. That also lets it measure which rules are fair.

The same matches showed that part one's yardstick was a low bar. The phone's Hard player beats the "heuristic player" from both sides, because its evaluation knows about forks (a square from which the king threatens two corners) and corner guards. Part two measures against Hard and against a three-move version of it, under the historical and Copenhagen rules separately (`experiments/ladder.py`).

### How fair are the rules between equal hand-written players?

Two copies of the phone's Hard player, looking two or three moves ahead, with 2% random moves for variety. The attacker's score, where 0.5 is even:

| Rules | Two moves deep (400 games) | Three moves deep (48 games) |
|---|---|---|
| Historical | 0.48 ± 0.05 | 0.19 ± 0.11 |
| Copenhagen | 0.30 ± 0.03 (half drawn) | 0.42 ± 0.13 |
| Old phone | 0.80 ± 0.03 | |
| Old training | 0.10 ± 0.03 | |

The answer depends on how well both sides play, so none of these is the fairness of the game itself. The historical rules are the most even at two moves and tilt to the defenders at three. Self-play should show where each settles.

## Graph networks

`graph_net.py` treats the 121 squares as nodes and joins each square, in each direction, to its neighbour, to the first piece in sight, and to the empty squares a piece could slide to. A move is scored as an edge, from the features of its two squares. The symmetric version treats all directions alike but combines opposite ones in pairs, because captures work that way, so turning the board turns the answer.

Same test as the architecture study (copy the heuristic player, 150k positions, 4 epochs), with controls for each ingredient:

| Network | Parameters | Copies the heuristic move | Train minus held-out |
|---|---|---|---|
| ResNet 64x6 + rays (previous best, re-run) | 529k | 51.4% | 3.7 |
| the same, trained on turned positions | 529k | 52.3% | 0.2 |
| the same, with moves scored as edges | 507k | 53.4% | 1.9 |
| Graph 64x6, a weight set per direction | 210k | 52.9% | 0.3 |
| **Graph 64x6, symmetric** | **154k** | **54.9%** | −0.4 |
| Graph 96x6, symmetric | 268k | 55.3% | 0.5 |

Scoring moves as edges is worth about 2 points on its own, symmetry about 1 to 2, and the graph network combines them in under a third of the parameters.

**Playing strength (H14a).** Trained to copy the heuristic player on the same 760k positions as H12a, the symmetric graph network scores −1.51 against it on the standard 40 games, and −2.15 ± 0.9 on 200 games a side. That is level with H11r, the best agent of part one (−1.85 on 100 games, −1.25 ± 1.2 on 120), but reached by imitation alone; earlier imitation-only networks scored −3.5 to −3.8 on 40 games. Against the scripted player it scores +4.75, the best of part one (before: +3.0). Head to head it is even (0.52 ± 0.07 over 200 games).

**A flaw in the earlier architecture study.** Its held-out positions were drawn from the same games as the training ones. Neighbouring positions share a result, so a network could lower its value error by recognising a game. The value errors in `arch_study.csv` and `arch_study_graph.csv` therefore reward memory, and the finding that bigger networks "mainly improve the value head" does not stand. Move copying is barely affected. New runs hold out whole games.

## S1: self-play across rule sets (started 22 December)

The symmetric graph network (64 channels, 6 layers, 216k parameters) is told the rules of each game as numbers. It first copied a hand-written player that looks two moves ahead, on games under all the rule sets, then plays itself with 64-guess searches (`experiments/configs/S1.yaml`).

**Starting point (S1@0), copying only.** Score with a 64-guess search over 80 games a cell, half as each side; 0.5 is level:

| Rules | Against the phone's Hard player | Against three moves deep |
|---|---|---|
| Historical | 0.93 ± 0.05 | 0.72 ± 0.10 |
| Copenhagen | 0.89 ± 0.05 | 0.52 ± 0.10 (attacking 0.33, defending 0.71) |

Its weak spot is attacking under Copenhagen rules, where the king must be held on four sides.

**Speed.** About 28,000 positions a second on the processor while the GPU learns.

**A rule was added after 10 rounds.** Checking the rules against the old sources found that `HISTORICAL` lacked a capture Linnaeus describes: when the king is on his throne with attackers on three sides, his man on the fourth can be captured against him. All three engines now have it (`guard_falls_beside_king`), and it is on in half of the random rule sets. Networks saved before get a 16th rule input with weight zero, so they play exactly as before until they learn what it means. Scores under the historical rules from S1@0 were measured without it; the rule comes up rarely.

**Against part one's agents (S1 after 15 rounds, about 20 minutes of self-play).** Part one's agents only know the old training rules, so these games use them, which favours the older agents: only about 5% of S1's games use those rules. 200 games a cell, half as each side; 0.5 is level (`experiments/versus_old.py`, `experiments/versus_old.csv`):

| Opponent | S1's network alone, sampling its moves | S1 searching 64 positions a move |
|---|---|---|
| H0, May baseline | 0.96 ± 0.03 | 1.00 (200 wins) |
| H11r, best trained agent of part one | 0.55 ± 0.07 | 0.99 ± 0.01 |
| H14a, symmetric graph network, imitation only | 0.35 ± 0.07 | 0.98 ± 0.02 |
| Heuristic player | 0.23 ± 0.06 | 0.94 ± 0.03 |

* On part one's headline number (reward against the heuristic player) S1 with search scores **+8.75**. The best of part one is −1.51 (−2.15 ± 0.9 on 200 games a side), without search.
* **The gain is the search and the network together.** Without search S1 is level with H11r and loses to H14a, a specialist in these rules. The older agents were not given a search, so this does not show how much of the gain a search alone would bring them.
* **Self-play itself is working.** Under the historical rules, with the same search on both sides, S1@15 scores 0.91 ± 0.05 against its own starting point (S1@0) over 120 games. The same match under Copenhagen rules was stopped before it finished, because it and the table above were slowing the training.

**After 20 rounds.** Score over 80 games a cell, 64-position search:

| Rules | Opponent | S1@0 | S1@20 | S1@20 attacking | S1@20 defending |
|---|---|---|---|---|---|
| Historical | Hard | 0.93 ± 0.05 | 0.99 ± 0.02 | 0.99 | 0.99 |
| Historical | Three moves deep | 0.72 ± 0.10 | **0.94 ± 0.05** | 0.93 | 0.95 |
| Copenhagen | Hard | 0.89 ± 0.05 | 0.87 ± 0.05 | 0.74 | 1.00 |
| Copenhagen | Three moves deep | 0.52 ± 0.10 | **0.70 ± 0.09** | 0.54 (was 0.33) | 0.86 |

How its own games end is changing too. Under the historical rules, attackers' wins by a closed ring went from 1% of games (rounds 0 to 4) to 13% (rounds 20 to 25), and escapes at the edge from 59% to 23%. Under Copenhagen rules, edge forts went from 3% to 12%.

**A flaw: the move limit was hiding won games.** Self-play games were cut off at 250 moves and counted as draws, to save time. By round 20 that was 17% of the historical games and about half of the Copenhagen ones, with attackers typically 19 to 5 ahead. `experiments/unfinished.py` set up 40 such final positions for each rule set and let S1@20 play both sides on for up to 300 more moves:

| Rules | Attackers win | Defenders win | Still undecided |
|---|---|---|---|
| Historical | 39 (after 61 more moves, median) | 0 | 1 |
| Copenhagen | 14 (after 176 more moves) | 12 (after 49 more moves) | 14 |

So nearly all the historical draws were attackers' wins with the wrong label. Positions from drawn games made up 44% of the training data (15% of the historical positions, 61% of the rest), and the network had learned to value them at about 0.

## S2: S1 with the real game's move limit (22 December)

Continues from S1's round 25 (network, optimiser and recorded positions) with one change: games may last 500 moves, the limit of the phone and desktop games (`experiments/configs/S2.yaml`). In the positions carried over, historical ones from drawn games are dropped, and the others from drawn games take the search's own value as their result. S1 stopped at round 25, so there is no parallel run without the change: S2 can be compared with S1@20 and with earlier rounds, but part of any gain would have come from more training anyway.

**At round 40.** 80 games a cell against the hand-written players, 100 against S1@20, 64-position search:

| Rules | Hard | Three moves deep | S1@20 | S1@20: attacking / defending |
|---|---|---|---|---|
| Historical | 0.98 ± 0.03 | 0.99 ± 0.02 | **0.75 ± 0.08** | 0.76 / 0.73 |
| Copenhagen | 0.91 ± 0.04 | 0.72 ± 0.09 | **0.64 ± 0.08** | 0.38 / 0.89 |

The hand-written players hardly separate the versions any more, so matches between versions are now the main yardstick (`experiments/logs/ladder_versions.log`, `ladder.csv`).

Self-play results also moved once games could finish: Copenhagen attackers win 14 to 17% (S1: 3%), and 18% are drawn (S1: about half). Under the historical rules attackers win 75 to 80%, so at this level those rules favour the attackers.

**The Copenhagen attack: two explanations ruled out.** Attacking against the three-moves-deep player stayed at 0.54.

* *The ladder's 300-move limit hides wins.* No: the same 40 games played on to move 500 (`experiments/ladder_limit.py`) go from 17 won, 9 drawn, 14 lost to 20, 1 and 19. Score 0.51.
* *The attackers cannot finish.* That was the reading of the unfinished games above, and it is at most a small part. In 1,205 self-play games from round 40 on, 33% end with the king in a corner, half of those by move 34, and 35% in an edge fort. Only 18% reach move 500.

**Edge forts, found by self-play.** Under Copenhagen rules the king also wins inside a fort on the edge that can never be broken. The hand-written teacher's evaluation does not mention forts. Share of Copenhagen games that end in one:

| Rounds | 0 to 4 | 20 to 25 | 26 to 39 | 40 to 50 |
|---|---|---|---|---|
| Forts | 3% | 14% | 31% | 35% |

It builds nearly always the same one, with four men, 4 or 5 squares from a corner (all but one of 444 forts since round 40). The commonest two shapes, with the king on either inside square, are 54% of forts since round 40:

```
. . D D . .        . . D D . .
. D . K D .        . D K . D .     (bottom row = edge of the board)
```

The fort rule is part of the published Copenhagen rules, so the idea is not new; what is new is that the network found this economical version and learned to steer for it. The attackers have not yet learned to stop it.

**More thinking fixes much of the Copenhagen attack.** S2@40 against the three-moves-deep player, 80 games:

| Positions searched per move | Score | Attacking | Defending |
|---|---|---|---|
| 64 | 0.72 ± 0.09 | 0.54 | 0.90 |
| 256 | **0.88 ± 0.06** | **0.78** | 0.98 |

So the network's knowledge is good enough to attack well when it looks further. That suggests training on deeper searches, which S3 tests.

**Rounds 60 to 90.** 80 games a cell against the hand-written players, 64-position search:

| Rules | Opponent | Round 40 | Round 60 | Round 80 |
|---|---|---|---|---|
| Historical | Hard | 0.98 | 1.00 | 0.98 |
| Historical | Three moves deep | 0.99 | 0.99 | **1.00** (80 wins) |
| Copenhagen | Hard | 0.91 (attacking 0.83) | 0.96 (0.93) | **0.99** (0.99) |
| Copenhagen | Three moves deep | 0.72 (attacking 0.54) | 0.77 (0.63) | **0.82 ± 0.08** (0.68) |

Under the historical rules S2@90 scores 0.71 ± 0.09 against S2@60 over 100 games (attacking 0.86, defending 0.55), so it is still improving after the hand-written players have nothing left to show.

**Without any search.** The same test as at round 15, under the old training rules, sampling moves from the network, 200 games a cell:

| Opponent | S1@15 | S2@90 |
|---|---|---|
| Heuristic player | 0.23 ± 0.06 | **0.47 ± 0.07** |
| H14a | 0.35 ± 0.07 | **0.50 ± 0.07** |

With a 64-position search S2@90 scores 0.96 ± 0.02 against the heuristic player, a reward of **+9.2** (S1@15: 0.94, +8.75).

The network alone is now level with both, although only about 5% of its games use these rules.

**What the search adds and what self-play adds (22 December).** S1@0 is where self-play started: the same network, which had only copied the heuristic player under every rule set. With the same 64-position search and the same test, reward against the heuristic player:

| Network | Alone | With a 64-position search |
|---|---|---|
| S1@0, before self-play | −8.2 | +7.8 (0.89 ± 0.03) |
| S1@15 | −5.45 | +8.75 (0.94 ± 0.03) |
| S2@90 | −0.6 | +9.2 (0.96 ± 0.02) |

* **On this yardstick most of the jump is the search.** A search takes the network self-play started from past everything in part one: S1@0 loses to H14a alone (0.10 ± 0.04) and beats it with a search (0.94 ± 0.03).
* **Self-play shows where the yardstick is not used up**: in the network alone (−8.2 to −0.6), and between versions that all have the same search. S2@100 is rated 888 points above S1@0 under the historical rules and 544 under Copenhagen, and against the three-move player under Copenhagen the score went from 0.52 to 0.89.
* So the old headline number should no longer be used to judge progress. H14a itself was not given a search: its value head predicts part one's shaped rewards, not the result of the game.

**One position per move, against the hand-written tree searches.** The network's first choice, with no look-ahead of its own except the engine's check for a win on this move or the next (it takes one, and does not allow one). 80 games a cell:

| Rules | Opponent | 1 position | 64 positions (S2@80) |
|---|---|---|---|
| Historical | Hard (two moves deep) | 0.92 ± 0.06 | 0.98 |
| Historical | Three moves deep | 0.87 ± 0.07 | 1.00 |
| Copenhagen | Hard | 0.93 ± 0.04 | 0.99 |

So most of its strength is now in the network itself, not in the search. This test is kinder than the one above, which samples moves at random from the network's preferences, has no win check and uses rules it rarely trains on.

**What limits progress (rounds 26 to 90).**

* *Hardware: making the games.* The GPU spends about 60% of its time learning and is never behind; it waits for new positions. Each training position costs about 107 network evaluations of search on the processor.
* *Teaching: the search has less and less to add.* The gap between what the network would play and what its 64-position search recommends (KL) fell from 0.136 (rounds 26 to 35) to 0.107, 0.093, 0.084, 0.080 and 0.077 (rounds 76 to 90), levelling off, while the network plays far better with 256 positions than with 64. Deeper training searches should have more to teach, which is what S3 tests.

**Measuring progress by self-play too.** Training has only ever used the network against itself; the hand-written players were the test. From here on the regular test is also the network against its own earlier versions (20 and 40 rounds back, 100 games under each rule set), and `experiments/ratings.py` turns those matches into Elo ratings. The strongest hand-written player stays as an outside check every 100 rounds, because a network that only ever meets itself can have a weakness that neither side knows how to use.

## S3: deeper searches for the training targets (started 22 December)

Starts from S2's round 60 with 128 positions per training search instead of 64 (`experiments/configs/S3.yaml`). S2 carries on from the same point as the control. Both search the same number of positions (65 million, S2's rounds 61 to 90), then meet head to head. S3 runs partly on battery, which does not matter because the work is counted in positions. Deeper searches give better targets but fewer of them, so the comparison is by search work, not by rounds. (Not by time either: strength checks and pauses slow the runs unevenly.)

**Result: no gain.** S3@80 searched 71.8 million positions after the split and S2@90 65.3 million (S3 also had to restart its games, which cost it about 5 million). 100 games a cell, 64-position search for both:

| Match | Historical | Copenhagen |
|---|---|---|
| S3@80 against S2@90 | 0.45 ± 0.09 | 0.47 ± 0.08 |
| S3@80 against S2@60 | 0.71 ± 0.09 | 0.68 ± 0.08 |
| S2@90 against S2@60 | 0.71 ± 0.09 | 0.72 ± 0.07 |

Over both rule sets S3 scores 0.46 ± 0.06 against S2. The better targets and the smaller number of them cancel out, so S2 carries on from round 90 as the main run.

## Self-play ratings

![Self-play rating: each version against earlier versions of itself](ratings.png)

From matches between versions only (`ratings.py`, drawn by `plot_ratings.py`), in Elo points above the network self-play started from:

| Version | Historical | Copenhagen |
|---|---|---|
| S1@20 | +342 ± 89 | +146 ± 59 |
| S2@40 | +527 ± 97 | +217 ± 61 |
| S2@60 | +683 ± 104 | +337 ± 71 |
| S2@80 | +815 ± 114 | +435 ± 82 |
| S3@80 | +826 ± 113 | +458 ± 84 |
| S2@90 | +841 ± 112 | +491 ± 81 |
| S2@100 | +888 ± 117 | +544 ± 89 |
| S2@120 | +977 ± 122 | +716 ± 98 |
| S2@140 | +1060 ± 128 | +761 ± 105 |
| S4@155 | +1086 ± 132 | +787 ± 110 |
| S5@200 (ten layers) | +1098 ± 146 | +902 ± 131 |
| S4@225 | +1140 ± 138 | +1002 ± 121 |
| S6@290 (lower learning rate) | +1180 ± 148 | +1202 ± 135 |
| S4@290 | +1186 ± 146 | +1187 ± 133 |
| S7@355 (handicap games) | +1172 ± 156 | +1320 ± 147 |
| S4@355 | +1204 ± 147 | +1322 ± 137 |
| S4@420 | +1208 ± 152 | +1418 ± 143 |
| S8@420 (no move out of reach) | +1229 ± 155 | +1399 ± 146 |
| S8@495 | +1262 ± 155 | +1502 ± 147 |
| S9@490 (stop decided games) | +1282 ± 159 | +1498 ± 150 |
| S9@560 | +1292 ± 167 | +1596 ± 160 |
| S9@620 | +1293 ± 167 | +1629 ± 160 |
| S10@585 (a wider network) | +1285 ± 174 | +1641 ± 167 |
| **S9@695** | **+1267 ± 172** | **+1684 ± 166** |

**Rounds 490 to 695: more practice still helps, except under the full historical rules.** 100 games a cell, 64 positions a move:

| | Historical | Historical, 21 attackers | Copenhagen |
|---|---|---|---|
| S9@620 against S9@490 | 0.54 ± 0.10 | **0.62 ± 0.10** | **0.67 ± 0.08** |
| S9@695 against S9@560 | 0.45 ± 0.10 | 0.58 ± 0.10 | **0.61 ± 0.08** |
| S9@695 against S9@620 | 0.48 ± 0.10 | 0.54 ± 0.10 | **0.60 ± 0.09** |

From the full historical start S9@695 scored a little below 50 against both, within the margin. Its attackers won about 90% of those games and its king 1% to 4%. With 21 attackers the rating is 1406 ± 153 (S9@490: 1321 ± 137).

**Round 495: a clear step under the Copenhagen rules.** 100 games a cell, 64 positions a move:

| S8@495 against | Historical | Historical, 21 attackers | Copenhagen |
|---|---|---|---|
| S8@420 | 0.53 ± 0.10 | 0.54 ± 0.10 | **0.69 ± 0.08** (attacking 0.44, defending 0.93) |
| S4@355 | 0.60 ± 0.09 | **0.74 ± 0.09** (0.63, 0.84) | **0.71 ± 0.08** (0.48, 0.93) |

Against the strongest hand-written player it scores 0.99 ± 0.02 under the historical rules, as at round 100, and 1.00 ± 0.00 under the Copenhagen rules (round 100: 0.89 ± 0.06; attacking 1.00, defending 1.00). (Ratings move a little as matches are added, so earlier rows can differ from what was written at the time.)

**Round 420, and a fairer yardstick.** Under the Copenhagen rules it is another 95 points up on round 355. Under the historical rules the rating looks flat from round 290, but the measure is at fault: the attackers win about 90% of those games whoever plays them, so each match ends near 50%. With 21 attackers, where the sides are about even, round 420 scores **0.65 ± 0.07** against round 290 and **0.72 ± 0.06** against round 225 (200 games each), about 100 and 165 points. From the full start the same match against round 290 gives 0.52 ± 0.10. So it went on improving at the historical game after round 290, and matches from now on are also played from the 21-attacker start.

Every main version was then rated from that start (100 games a match, against the two versions before it):

| Round | 0 | 20 | 40 | 60 | 80 | 100 | 155 | 225 | 290 | 355 | 420 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Rating | 0 | 334 | 476 | 548 | 664 | 739 | 856 | 1019 | 1051 | 1159 | 1181 |

The margins are 85 to 127 points against round 0. The last step, 355 to 420, is not a clear gain (0.55 ± 0.10 head to head). S8@495 comes to 1274 ± 134 on this scale, and S9@490 to 1321 ± 137. S7@355, trained on handicap games, comes to 1203 ± 136 on this scale, level with S4@355.

**Round 290:** another 190 points under the Copenhagen rules in 65 rounds, with 0.74 ± 0.07 against round 225 (attacking 0.56, defending 0.92), and 50 under the historical rules, where the attackers now score 0.93 and the defenders 0.17.

**Round 225:** under the Copenhagen rules it is still climbing, by about 3 points a round since round 155, and scores 0.82 ± 0.06 against that version (attacking 0.72, defending 0.92). Under the historical rules it has nearly stopped, at less than 1 a round. Part of that is the game and not the player: S4@225 scores 0.93 attacking S4@155 and 0.26 defending, so the side now decides most games, and a match that is mostly decided by the sides cannot show much difference between the players.

**Up to round 155:** still climbing under both rule sets. Under the historical rules it has slowed from about 17 points a round at first to 4 or 5 since round 80. Under the Copenhagen rules it gained 4 to 7 a round up to round 100, 9 from there to 120 and 2 to 140, but those two are single steps with wide margins: from 100 to 140 it is 5 a round, as before. S2@140 scores 0.77 ± 0.06 against S2@100 there (attacking 0.75, defending 0.79). Under the historical rules the attackers do better and better: S2@140 scores 0.98 attacking S2@100 and 0.46 defending. Ratings move a little as matches are added. In matches between versions the Copenhagen defenders still do far better than the attackers.

**The outside check at round 100**, against the strongest hand-written player, 100 games: historical 0.99 ± 0.02, Copenhagen 0.89 ± 0.06 (attacking 0.78, defending 0.99; at round 80 it was 0.82, 0.68 and 0.96). No sign of a weakness hidden by training only against itself.

## S4: shallower searches for the training targets (22 December)

S3 showed that 128 positions a search are no better than 64 for the same work, but nothing below 64 has been tried: 64 was a starting guess. S4 continues S2 from round 110 with searches of 32 positions, with S2 itself as the control.

* **For it:** each training position should cost about 78 network evaluations instead of 108, so S4 gets about 1.4 times as many. The GPU, which spends 63% of its time learning at full speed, would go up to about 87%, so it should still keep up.
* **Against it:** the search now disagrees with the network less and less, and a shallower one will have even less to correct.
* **How it is judged:** 100 games under each rule set against S2 after 65 million positions of search each (S4 gets 5 million more, because it has to start its games afresh).

If 32, 64 and 128 all come out level, the depth of the training search is not what limits progress, and the next experiment is a bigger network.

**Result: level with 64, for the same work.** S4 did as expected: 80 evaluations per training position (S2: 108) and the GPU learning 81% of the time (S2: 60%).

| S4@155 against S2@140 | Historical | Copenhagen | Both |
|---|---|---|---|
| The 100 games planned | 0.54 ± 0.10 | 0.56 ± 0.08 | 0.55 ± 0.06 |
| With 300 more | 0.54 ± 0.05 (attacking 0.86, defending 0.23) | 0.55 ± 0.04 (0.42, 0.68) | **0.55 ± 0.03** |

The first 100 games did not decide it, so 300 more were played under each rule set, a number fixed beforehand. The lead is about 30 points, and S4 also did more work than intended: 72.9 million positions to S2's 65.1, because runs are only saved every five rounds. Restarting its games explains about 2 million of the 8. At the rate S2 improved from round 100 to 140 the other 6 are worth about 13 points, which leaves a lead of about 20 ± 20: too little to tell from none. Plotted against the work done (`ratings.png`), S4 lies on S2's own line.

So between 32 and 128 the depth of the training search hardly matters. It is a trade: shallower searches give more training positions, deeper ones better targets, and the two cancel out. Below 32 the GPU would no longer keep up. S4 carries on as the main run, because it is at least as good and leaves the GPU less idle.

## S5: a deeper network (started 22 December)

The search depth is not the limit and neither is the amount of data at a given depth, so the network itself comes next. S5 is S4 from round 160 with ten layers instead of six (341k parameters instead of 217k).

* **No fresh start.** A layer adds something to what it is given, and a new one adds nothing until it is trained. `deepen.py` puts four such layers at the end, so S5 begins by giving exactly the same moves and values as S4 (checked: the difference is 0 over 40 positions).
* **The price:** 1.75 times as much computing for each position.
* **How it is judged:** S4 carries on from round 160 for 100 million positions as the control, S5 gets the same computing time, which is 57 million positions (and 3 million more, to start its games afresh). Then 200 games under each rule set, twice: with the same number of positions a move, and with the same thinking time (S4 looks at 64 positions, S5 at 37).
* **What to expect:** a bigger network usually learns more slowly at first and gets further in the end, so level after one hour would already speak for it.

**Result: clearly weaker, so S4 stays the main run.** S5@200 against S4@225, 200 games a cell (`ladder.csv` and `equal_time.csv`):

| | Historical | Copenhagen | Both |
|---|---|---|---|
| Same search: 64 positions each | 0.44 ± 0.07 (attacking 0.83, defending 0.06) | 0.36 ± 0.06 (0.19, 0.53) | **0.40 ± 0.04** |
| Same thinking time: 37 against 64 | 0.41 ± 0.07 (0.75, 0.07) | 0.20 ± 0.05 (0.09, 0.31) | **0.30 ± 0.04** |

That is about 70 points behind with the same search and 145 with the same time.

* **The computing was equal.** S5 searched 64.3 million positions and S4 104.8 million. Measured side by side afterwards, S5 is 1.61 times as slow for each position, and 64.3 x 1.61 is 104.
* **Why it fell behind.** For the same computing S5 got 0.60 million new training positions against S4's 1.12 million, and so about half as many training steps, and its GPU was busy only 49% of the time. After that, it was still a little worse than S4 at predicting its own searches and results, not better.
* **The equal-time match was a little strict on S5.** The plan's 37 positions came from the earlier measurement of 1.75; 1.61 would have given it 40. That cannot explain a gap this size.
* **What this does not say.** It covers one hour of training. A bigger network may still go further given many hours, but it would first have to make up this ground, and in play it pays the 1.61 on every move.

So neither the depth of the search nor the size of the network is what holds the player back at this stage: it is the number of positions it can learn from.

## Which rules are fair? (23 December)

![Who wins when the network plays itself, by rules](balance.png)

The stronger the network gets, the more the attackers win under the historical rules: 82 to 86% of its training games by round 230. `balance.py` lets S4@225 play itself under those rules with one thing changed at a time, 200 games each (`balance.csv`). It is told the rules and has trained on random mixtures of most of them, so it needs no new training.

* **Most rules hardly matter.** Who moves first, whether a closed ring wins, whether the throne can be crossed, whether the king can capture, whether a guard beside him is safe: attackers still win 80 to 85%. Those include the settings our reconstruction had to add or guess, so the imbalance does not come from them.
* **Two changes help the defenders only to a draw.** If positions may repeat, attackers win 49%, defenders 8% and 44% are drawn. With escape at the corners it is 64%, 6% and 31%.
* **How the king is caught decides the game.** If four attackers are needed instead of two, the defenders win **200 games out of 200**. This is the rule the English translation of 1811 turned round, and players found that the king then won too easily. The network, which knows nothing of that, agrees completely.
* **A handicap makes it fair without touching the rules.** With 22 attackers they score 0.63 ± 0.07, with 21 they score **0.45 ± 0.07**, with 20 0.35 ± 0.07 and with 16 they win 1 game in 200. The ones left out stand alone in front of each group.
* **Copenhagen leans the other way:** attackers win 13%, defenders 46% and 41% are drawn, a score of 0.34 ± 0.05.

What this cannot say: these are games between two copies of one network, which may be better at one side than the other, or miss a defence that a stronger player would find. It has never trained with fewer attackers either. The Vikings may also have used other rules, which is where most of the uncertainty lies.

**Repeated with the newest version (29 December).** S9@695, the same test, 200 games each, no two games alike except one pair under the Copenhagen rules. Attackers won, drawn, defenders won:

| Rules | Round 225 | Round 695 |
|---|---|---|
| Historical | 168 / 15 / 17 | 190 / 5 / 5 |
| Defenders move first | 160 / 24 / 16 | 189 / 7 / 4 |
| Ring does not win | 159 / 18 / 23 | 187 / 4 / 9 |
| Throne can be crossed | 164 / 19 / 17 | 181 / 4 / 15 |
| Guard beside king is safe | 162 / 10 / 28 | 193 / 3 / 4 |
| King beside throne caught by two | 170 / 19 / 11 | 188 / 6 / 6 |
| King cannot capture | 164 / 30 / 6 | 173 / 25 / 2 |
| Repetition allowed | 98 / 87 / 15 | 131 / 65 / 4 |
| Escape in the corners | 128 / 61 / 11 | 170 / 28 / 2 |
| King caught by four | 0 / 0 / 200 | 0 / 0 / 200 |
| 22 attackers | 123 / 7 / 70 | 145 / 3 / 52 |
| 21 attackers | 89 / 2 / 109 | 96 / 0 / 104 |
| 20 attackers | 68 / 2 / 130 | 39 / 2 / 159 |
| 16 attackers | 1 / 0 / 199 | 0 / 0 / 200 |
| Copenhagen | 26 / 82 / 92 | 63 / 40 / 97 |

* **The attackers have pulled further ahead.** Under the historical rules they now win 95%, against 84% at round 225. Under the Copenhagen rules they win 32% instead of 13%, and half as many games are drawn, so their score rises from 0.34 to 0.42.
* **The conclusions stand.** How the king is caught and where he escapes decide the game, 21 attackers make the historical game even (0.48 ± 0.07), and the other rules matter little. The one change that still softens the attackers' lead is letting positions repeat, which turns a third of the games into draws.

## S6: a lower learning rate (started 23 December)

The learning rate has been 0.0007 since the first round. AlphaZero-style runs often jump when it is lowered. S6 is S4 from round 225 with 0.00025.

* **For it:** the network may be hopping around a good answer rather than settling on it.
* **Against it:** the player already uses a running average of the weights, which smooths much of that out, and a lower rate also learns new things more slowly.
* **How it is judged:** S4 carries on from the same saved point as the control. Both start their games afresh and search 100 million positions. Then 200 games under each rule set, 64 positions a move.

**Result: no difference, so S4 carries on unchanged.** S6@290 against S4@290, 200 games a cell, both after 102 million positions:

| Historical | Copenhagen | Both |
|---|---|---|
| 0.48 ± 0.07 (attacking 0.86, defending 0.10) | 0.51 ± 0.06 (0.26, 0.76) | **0.49 ± 0.05** |

Against S4@225, where they started, they are level too: S6 scores 0.58 and 0.78, S4 0.55 and 0.74 (100 games each, ± 0.07 to 0.10). The lower rate fits its own searches more closely (gap 0.047 against 0.057) but predicts results slightly worse (error 0.251 against 0.240), and neither shows in play. The running average of the weights probably already does what a lower rate would.

## S7: handicap games (started 23 December)

Under the historical rules the attackers win 85 to 90% of the training games, so most of those games teach little: the defenders see few positions they can still save, and the attackers are seldom punished for a mistake. In S7 half of the historical games start with one to four attackers missing, picked at random, which makes them even on average ("Which rules are fair?" above). Go programs do the same with handicap games. Otherwise it is S4 from round 290.

* **For it:** closer games, more varied openings, and practice at the fair start with 21 attackers.
* **Against it:** a fifth of all games no longer start from the position it is judged on.
* **How it is judged:** as S6, with S4 from the same saved point as the control and 100 million positions each, then 200 games each under the historical rules, the Copenhagen rules, and the historical rules with 21 attackers.

**Result: no stronger, so S4 carries on unchanged.** S7@355 against S4@355, 200 games a cell, after 99.5 and 100.3 million positions:

| Historical, 24 attackers | Historical, 21 attackers | Copenhagen | All 600 games |
|---|---|---|---|
| 0.45 ± 0.07 (attacking 0.84, defending 0.07) | 0.55 ± 0.07 (0.50, 0.60) | 0.50 ± 0.06 (0.28, 0.72) | **0.50 ± 0.04** |

The handicap did make the games even: attackers won 43% of them, against about 87% with all 24. But the closer games did not make a better player. If anything it moved a little strength from the full game to the handicap game, though neither difference is beyond chance. S7 stays the first choice if the fair start with 21 attackers becomes part of the game.

**Five experiments, one lesson.** Deeper searches (S3), shallower ones (S4), more layers (S5), a lower learning rate (S6) and handicap games (S7) all came out level or worse for the same computing. What has worked every time is more games: the main run has gained 100 to 200 points an hour under the Copenhagen rules all through.

## What it worked out for itself

`strategies.py` replays the recorded training games and sorts them by how they were won (`strategies.csv`, drawn by `plot_strategies.py`). 1,000 games a stage, drawn at random. Redone on 29 December to cover the whole run: the first version took the first 1,000 of each stage and ended at round 360. From round 426 most games stopped once the winner was clear. Leaving those out would hide the clearest wins, so the network of that stage plays them on, choosing its moves as in training; 98 to 99% go to the side the search had named.

![How the games were won](strategies.png)

* **Forts, and the answer to them (Copenhagen).** A king who builds an unbreakable fort at the board's edge wins. Forts went from 3% of games to 33% by round 60, and then back to 4%, as the attackers learned to stop them. The defenders went back to running for a corner.
* **Winning without catching the king (Copenhagen).** Catching him takes four attackers and stayed below 10% of games up to round 355. Instead the attackers learned to take the other defenders and pin him until he has no legal move, which loses: from none to 23% by round 220, and it has stayed there.
* **Catching him after all (Copenhagen).** From round 355, when it began to try every move, that share climbed from 7% to 21%. Draws went from 5% to almost none.
* **Shutting everyone in (historical).** Closing a ring round the king and every defender won 18% of games at round 60, and wins 6% now that the attackers mostly catch the king outright (83%).
* **Striking first (historical).** The attackers make the first capture in 84% of the latest games, against 11% at the start, and lose 2.7 pieces a game instead of 7.9.
* **A shared reply that came and went.** By round 405 the defenders answered f10-c10 with g7-g10 58% of the time under the historical rules. Now it is 13%, and no reply is above 20% under either set of rules.

These are training games, with some random choices and a shallow look-ahead. The first version of this study counted "no move left" as a closed ring under the Copenhagen rules. Checking the final positions showed 154 of 177 were not rings, and the labels above are corrected.

**What it had not worked out by round 355: its openings.** (See "Did it get stuck?" for what came next.) The network began as a copy of a hand-written player, and still opens as that player did. Under the Copenhagen rules all but a handful of the recorded training games open with one of 2 moves out of 15 (f10-b10 or d11-c11, both guarding a corner; mirrored moves count as one). It gives each of the others less than 1 chance in 1,000 before searching, and training looks only at the 16 likeliest moves, which are the mirror images of those two. Its own search rates several others as highly (`openings.py`). In 155 positions from recent Copenhagen games, a move outside the 16 likeliest looked better by more than 0.05 in 6%, nearly always for the defenders. That is a rough figure, since it takes the best of three alternatives by the network's own judgement.

**Do the openings matter? Under the Copenhagen rules, yes.** `first_moves.py` has S4@355 play itself from every different first move, searching 64 positions a move, with noise in the first ten moves only (`first_moves.csv`). The 80-game round picked out three openings, which were then played again with 200 fresh games each:

| Copenhagen opening | Share of training games | Attackers' score, 80 games | Again, 200 fresh games | In training games, rounds 290 to 365 |
|---|---|---|---|---|
| d11-c11 | 39% | 0.50 ± 0.10 | **0.42 ± 0.06** | 0.35 ± 0.01 (4,711 games) |
| d11-d9 | never, bar one game | 0.41 ± 0.09 | **0.35 ± 0.06** | |
| f10-b10 | 61% | 0.26 ± 0.09 | **0.25 ± 0.05** | 0.33 ± 0.01 (7,261 games) |

The fresh games are the ones to trust, as the best of 15 looks better than it is the first time. The network's favourite opening is the weakest of the three, and with no noise it plays nothing else. It cannot learn that from its own games, because there the two openings score about the same: training games are searched less deeply and keep their noise to the end, which hides the difference. The other openings scored between 0.08 and 0.33.

Under the historical rules the attackers score 0.73 to 0.94 from every opening, so no first move makes that game even.

## S8: no move out of reach (started 23 December)

In the searches that become training targets, a quarter of the first policy is spread evenly over every legal move, much as AlphaZero adds noise to its first move. Moves that the search tries and likes keep the extra weight in the training target, and moves it never tries keep the network's own opinion, so the target is hardly blurred. All 15 Copenhagen openings then get tried. Otherwise it is S4 from round 355.

* **For it:** it can find moves that self-play has ruled out without ever trying them.
* **Against it:** some training moves are weaker, and part of each search goes to moves that turn out badly.
* **How it is judged:** as S6, from round 355: 100 million positions each, then 200 games under each rule set, and 200 from the historical start with 21 attackers.

**Result: about level, and it overlooks less, so it becomes the main run.** S8@420 against S4@420, after 96.6 and 99.5 million positions, 200 games a cell. The usual matches begin with two random moves, which skip the openings this was meant to improve, so a second set was played in which the networks choose their own openings (`ladder.py --own-openings`; training's noise in the first ten moves makes the games differ):

| | Historical | Historical, 21 attackers | Copenhagen | All |
|---|---|---|---|---|
| Two random moves first | 0.52 ± 0.07 | 0.54 ± 0.07 | 0.51 ± 0.06 | 0.52 ± 0.04 |
| Own openings | 0.49 ± 0.07 | 0.56 ± 0.07 | 0.49 ± 0.06 | 0.51 ± 0.04 |

Over all 1,200 games that is **0.52 ± 0.03**, too close to call.

* **It overlooks fewer good moves.** In the same positions from recent games, a move outside the 16 likeliest looks better by over 0.05 in 3% (Copenhagen) and 4% (historical), against 5% and 6% for S4@420. That is about 5 positions against 8 in each sample of 150, so it is only a sign.
* **Its openings have hardly moved.** It tries all 15 Copenhagen openings, but 95% of its games still begin with the same two, now in more equal shares (51% and 44%). Training games score those two alike, as found above, so there is little to learn from.
* **Why it carries on although the match is level:** it costs nothing in strength, its games are shorter, and it cannot be locked into what its hand-written teacher played. This is a judgement, not a proven gain.

## S9: stop when the game is decided (23 December)

About 39% of S4's training positions come from searches that are already over 95% sure of the winner, and in those the other side wins (or draws) only about 1% of the time. In S9 a game ends once the search has been that sure of the same winner for four moves in a row, and counts as won. One game in ten is played to the end, to practise finishing and to measure how often the call is wrong (`wrong_calls` in the log). Otherwise it is S8 from round 425.

* **For it:** more of the same computing goes to positions where the moves still matter.
* **Against it:** wrong calls become wrong results to learn from, and it may get worse at finishing a won game.
* **How it is judged:** as S8, from round 425, with 200 games in each cell of the table above.

**Result: a small, clear gain, so it becomes the main run.** S9@490 against S8@495, after 101.4 and 102.7 million positions, 200 games a cell:

| | Historical | Historical, 21 attackers | Copenhagen | All |
|---|---|---|---|---|
| Two random moves first | 0.52 ± 0.07 | **0.59 ± 0.07** | 0.50 ± 0.06 | 0.54 ± 0.04 |
| Own openings | 0.53 ± 0.07 | **0.59 ± 0.07** | 0.55 ± 0.06 | 0.55 ± 0.04 |

Over all 1,200 games that is **0.55 ± 0.03**. Most of it shows with 21 attackers, the start that leaves both sides a chance; under the full historical rules the attackers win nearly every game whoever plays them.

* **More games for the same work:** 93,067 in rounds 426 to 490, against 55,089 for S8 in the same rounds, which is about 60% more for each position searched.
* **The call is nearly always right.** In the games played on after the call, the first winner it named was the wrong one 1.1% of the time up to round 490 and 1.4% up to round 695. (Corrected on 29 December. This first said 0.4%, the average of `wrong_calls`, which also counted games that were ending on the very move of the call and so could not go wrong. The log now leaves those out, so `wrong_calls` in runs up to S10 is too low by a factor of about 2.6.)
* **It can still finish a won game:** it beats the strongest hand-written player 100 to 0 under the historical rules and 100 to 0 under the Copenhagen rules.
* **Against S8@420**, 100 games a cell: 0.59 ± 0.10 (historical), 0.58 ± 0.10 (21 attackers), 0.63 ± 0.08 (Copenhagen).
* **One caution:** this is the seventh change tried this way, and with seven tries one lucky result is less surprising. At 0.55 ± 0.03 luck is still unlikely.

## S10: a wider network, grown from the trained one (started 23 December)

In the first network test the symmetric graph network with 96 channels scored 55.3% and the one with 64 scored 54.9%, on 5,000 positions (margin about 1.4 points). The smaller one was used because that gap is within the noise and the wider one is slower. S5 had also shown that a network 1.6 times as slow lost at equal computing. Neither result says what happens over many hours, so this tests it directly.

* **Growing instead of starting again:** `grow.py` widens S9's network from 64 to 96 channels (216,726 to 406,326 weights). Every weight from a new part into an old one starts at zero and the old channels keep their own normalisation, so the wider network first gives exactly the same answers (largest difference on 4,000 positions: 0). The optimiser's running averages and the 600,000 recorded positions come along too.
* **Cost:** 1.44 times as long per position on the processor.
* **How it is judged:** S9 carries on from round 495 as the control. Both train alone on the laptop for two hours at their usual speed, then play each other as in S9, looking at the same number of positions and then at the same thinking time.

**Result: no gain, so S9 stays the main run.** S10@585 against S9@620, after 2.03 and 2.04 hours of training (141 and 196 million positions, 135,000 and 188,000 games), 200 games a cell:

| | Historical | Historical, 21 attackers | Copenhagen | All |
|---|---|---|---|---|
| Two random moves first | 0.49 ± 0.07 | 0.48 ± 0.07 | 0.52 ± 0.06 | 0.49 ± 0.04 |
| Own openings | 0.52 ± 0.07 | 0.51 ± 0.07 | **0.43 ± 0.06** | 0.48 ± 0.04 |
| Same thinking time (44 positions against 64) | 0.46 ± 0.07 | **0.40 ± 0.07** | **0.41 ± 0.06** | **0.42 ± 0.04** |

* **At the same number of positions it is about level:** 0.49 ± 0.03 over 1,200 games. The extra width made up for 28% fewer practice games, but no more than that.
* **At the same thinking time it is clearly weaker:** 0.42 ± 0.04 over 600 games. That is what counts for a player on a phone.
* **What this does not show:** two hours is short next to the nine that came before. The wider network might pull ahead over days, when practice is no longer what limits it.

## Did it get stuck in its own habits? (29 December)

A player that only meets itself can settle on a few lines and stop looking for others. What the practice games did against that:

* **Noise at every move.** Gumbel noise is added to the network's scores when the search picks its 16 candidate moves and when it chooses among them, so the move played is not simply the likeliest one.
* **Three moves in four are played after a quick search** of 16 positions, and one in four after 32.
* **A quarter of the games use made-up rules**, so the same line does not always work.
* **From round 355 (S8), a quarter of the first policy is spread over every legal move** in the searches that become training targets.

Not tried: a bonus for uncertainty in the loss, a higher temperature when choosing the move to play, or training against older versions or other kinds of player.

**The noise alone was not enough.** `practice.py` takes 800 practice games at each stage and counts those whose first moves match another game's (`variety.csv`; turned and mirrored games count as the same):

| Rounds | Copenhagen, alike after 4 moves | after 6 | first moves used | Historical, alike after 4 | after 6 | first moves used |
|---|---|---|---|---|---|---|
| 0 to 5 | 9% | 1% | 2 | 6% | 2% | 15 |
| 20 to 40 | 8% | 0% | 2 | 13% | 1% | 13 |
| 60 to 80 | 13% | 4% | 2 | 17% | 2% | 9 |
| 100 to 120 | 20% | 3% | 2 | 26% | 6% | 6 |
| 150 to 170 | 28% | 12% | 2 | 52% | 28% | 6 |
| 220 to 240 | 61% | 44% | 2 | 63% | 39% | 7 |
| 280 to 300 | 78% | 65% | 3 | 65% | 40% | 6 |
| 335 to 355 | 86% | 74% | 2 | 72% | 45% | 6 |
| 405 to 425 | 50% | 31% | 13 | 51% | 26% | 14 |
| 540 to 560 | 23% | 8% | 15 | 30% | 10% | 15 |
| 675 to 695 | 25% | 10% | 14 | 15% | 7% | 16 |

The noise only chose between moves the network already gave some weight, and that weight shrank as it grew surer of itself. Under the Copenhagen rules it kept to two first moves for 355 rounds. S8's head-to-head result (level, 0.52 ± 0.03) hid how much this changed: the games became varied again within 70 rounds. A control says it was this change and not more practice: S4 carried on without it to round 425, and in its rounds 405 to 425 89% of Copenhagen games were alike after 4 moves (S8: 50%) and 74% of historical ones (S8: 51%), with 2 and 7 first moves (`variety_control.csv`).

**It has changed its openings.** In the last 20 rounds f10-b10 opens 44% of Copenhagen games (62% in rounds 335 to 355), d11-d9 27% (none), d11-c11 19% (38%) and e11-e9 4% (none). `first_moves.py` with S9@695, 200 games from each: d11-d9 0.42 ± 0.06, f10-b10 0.41 ± 0.06, e11-e9 0.33 ± 0.06, d11-c11 0.29 ± 0.05. So the two it now plays most are the two that do best. At round 355 its favourite had been the weakest of the three tested.

## Different opponents (29 December)

The ratings compare versions of one network, so a weakness they all share would not show. `styles.py` plays S9@695 against players it never practised with. Four are the plain search player with a strong taste added (`styled` in `engine.c`), three moves deep: the hunter takes pieces whenever it can, the rusher sends everyone at the king or runs with him, the wall builder shuts everyone in or keeps the king at home, and the edge player holds the rim or takes the king there. The wild one plays three moves in ten at random. "Strange" starts after twelve random moves. "Early" is the network from before any self-play, looking at 1,024 positions a move. S9@695 looks at 64. Won / drawn / lost, half the games on each side (`styles.csv`, and the games it did not win in `styles_lost.jsonl`):

| Opponent | Historical | 21 attackers | Copenhagen |
|---|---|---|---|
| hunter | 99 / 1 / 0 | 99 / 0 / 1 | 96 / 4 / 0 |
| rusher | 100 / 0 / 0 | 100 / 0 / 0 | 99 / 0 / 1 |
| wall | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| edge | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| wild | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| strange | 100 / 0 / 0 | 97 / 1 / 2 | 99 / 1 / 0 |
| deep | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |
| early | 32 / 7 / 1 | 35 / 5 / 0 | 34 / 6 / 0 |

* **It held up:** 5 losses and 25 draws in 2,220 games. The hardest opponent was its own younger self with 16 times the search.
* **The styles are real.** Against the plain player, over 16 historical games a side, the hunter's king side lost 2.5 guards a game and took 10.3 attackers (the plain player's: 4.9 and 6.8), and the wall builder's king made 15% of his side's moves (the rusher's: 36%). The hunter also beat the plain player 21 games to 7, so it is now the strongest hand-written player here.
* **On instinct** (one position, the network's first idea) differences show better:

| Opponent (Copenhagen, 100 games) | S4@355 | S9@695 |
|---|---|---|
| hunter | 0.82 ± 0.07 | 0.94 ± 0.04 |
| wall | 0.99 ± 0.02 | 0.98 ± 0.03 |
| strange | 0.95 ± 0.04 | 0.99 ± 0.02 |
| deep | 0.98 ± 0.02 | 1.00 ± 0.00 |

S9@695 is clearly better against the hunter and level or slightly better elsewhere. It has also played 3.4 times as many games, so this does not say how much is due to trying every move.

A hunter looking four moves ahead was also started, but was stopped after 12 minutes without a finished match, so there is no result.

**What this does not show.** All of these are weaker than the network, and all but one share the same hand-written evaluation underneath. The hard test would be an opponent trained only to beat this version, which might find a hole that no fixed style does. That needs new training.

## Checking the write-up (29 December)

Every chart was recomputed from the game records and match results with separate code. Ratings, experiment scores, game totals, the network exam, the first attempts and the sample games came out the same (the ratings within a point, with a second solver, and their margins within about 8% by simulation). What was wrong or out of date:

* **Who won the practice games** used the log's running averages of the last 1,500 games, which smeared the curve: at worst 20 moves in length and 5 points in draws. It now counts every game (`practice.csv`).
* **How games were won** stopped at round 360. It now covers the whole run.
* **Stopping early** named the wrong winner 1.4% of the time, not 0.4%.
* **Fairness** came from round 225. Repeated with round 695.
* **Openings** came from round 355, and the network has since changed them.
