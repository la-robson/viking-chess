# A graph neural network that plays Hnefatafl

Hnefatafl is a Viking board game: a king and 12 guards try to escape from the middle of the board, and 24 attackers try to stop them. I trained a graph neural network (GNN) to play it on my laptop, first by copying scripted players and then with reinforcement learning, by playing against itself.

<img src="assets/start.png" width="199" alt="The starting position: the king in the middle, 12 guards around it, and six attackers on each side">

* **It's small.** The final network has 217k parameters, and self-play took 12 hours or so on a MacBook (M5).
* **It beats the scripted players.** With a 64-position look-ahead, it beats the strongest one 99 games to 1 under the historical rules and 100 to 0 under the modern (Copenhagen) rules. I haven't tested it against strong human players or other Hnefatafl programs.
* **It plays many versions of the game.** Nobody knows the full original rules, so the network is told which rules it's playing by, and a quarter of its practice games used random ones.

## Try it

You need Python (I used 3.14) and a C compiler. I've only run it on macOS.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python play_gui.py
```

The arrows in the menu pick the opponent, from the scripted player to any saved version of the network. To play in the terminal instead:

```bash
.venv/bin/python play.py --play_as defender --rules copenhagen --self_play S9@695
```

## How it works

Every square is a node. In each of the four directions, it's linked to the empty squares a piece could slide to and to the first piece in the way, so the links change as the pieces move. A move is also a link, and the network picks one by scoring them. All four directions share the same weights, so turning or mirroring the board turns or mirrors the answer (`graph_net.py`).

Training has two steps:

```bash
# 1. Copy a scripted player that looks two moves ahead
.venv/bin/python imitate.py --config experiments/configs/S1.yaml --out runs/warm/S1.pt
# 2. Play against itself, guided by a tree search
.venv/bin/python selfplay.py --config experiments/configs/S1.yaml --hours 6
```

## What's in here

| File | What it does |
|---|---|
| `graph_net.py`, `networks.py` | The graph network |
| `selfplay.py`, `imitate.py` | Self-play training, and the pre-training before it |
| `rules.py` | The rule sets: my reconstruction of the historical rules, the modern Copenhagen rules, and random ones |
| `engine.c`, `mcts.c`, `net.c` | The rules, the tree search and the network in C, compiled the first time they're used (`fast_engine.py`, `tree_search.py` and `fast_net.py` wrap them) |
| `models/` | Saved networks. `S9_round695.pt` is the final one |
| `scripted.py`, `heuristics.py` | The scripted players |
| `play_gui.py`, `play.py` | Play in a window or in the terminal |
| `phone/` | A version for phones, with the network running in JavaScript |
| `experiments/` | [The full log](experiments/README.md): every run, including the ones that didn't work |
| `game.py`, `train.py`, `pretrain.py` | [The first version](experiments/early_runs.md), trained with PPO and without the graph network |

## Tests

```bash
.venv/bin/python -m unittest
```

They take two or three minutes. The ones for the phone version are skipped if Node isn't installed.

## License

You can use, change and share this for anything noncommercial, under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). Commercial use isn't allowed. The libraries in `requirements.txt` have their own licenses.

Required Notice: Copyright 2026 Lauren Robson (https://github.com/la-robson/viking-chess)

Built with help from [Claude](https://claude.com/claude-code).
