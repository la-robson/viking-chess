"""
Checks the phone page's self-play network and its search (phone/net.js, phone/models/)
against the C versions that the desktop game uses (net.c through fast_net.py, mcts.c
through tree_search.py). Needs node; the tests are skipped without it.

Run with:  python -m unittest test_phone_net

Set PHONE_NET_POSITIONS to compare more searches (they are the slow part).
"""
import json
import os
import subprocess
import sys
import unittest

import numpy as np

from fast_engine import Engine, Rules, SearchAgent
from fast_net import FastNet
from game import HnefataflEnv
from game_log import phone_rules, rule_config_from_phone
from networks import load_network
from play import self_play_versions
from rules import COPENHAGEN, HISTORICAL, OLD_PHONE, random_rules
from test_phone_rules import NODE, SAVED_SHAPE
from tree_search import Forest, legal_lists, position_hash

PHONE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phone")
sys.path.insert(0, PHONE)
from export_models import pack  # noqa: E402

SEARCHES = int(os.environ.get("PHONE_NET_POSITIONS", 45))


def run_js(code, data):
    """Runs `code` (a function of the engine T, the network code X and the data) in node and returns its result."""
    script = ("globalThis.self = globalThis; const T = require(process.argv[1] + '/engine.js'), X = require(process.argv[1] + '/net.js');"
              "const data = JSON.parse(require('fs').readFileSync(0));"
              f"console.log(JSON.stringify(({code})(T, X, data)));")
    out = subprocess.run([NODE, "-e", script, PHONE], input=json.dumps(data), capture_output=True, text=True)
    if out.returncode:
        raise AssertionError(out.stderr)
    return json.loads(out.stdout)


SEARCH = """(T, X, {model, jobs, simulations}) => {
  const net = X.decode(model);
  return jobs.map(({board, side, rules, moves}) => {
    const search = new X.Search(net, Int8Array.from(board), side, rules, {simulations, twice: T.repetition(moves || [], rules).twice});
    while (search.step());
    const r = search.result();
    return {...r, probs: Array.from(r.probs)};
  });
}"""


def playable(rules):
    """Rules that the page can play: it has no switch for these two options."""
    return dict(rules, king_beside_throne_needs_all_sides=True, sandwich_is_fatal=False)


def positions(number, seed=1):
    """Positions from sensible and careless games: a third each under historical, Copenhagen and random rules."""
    rng = np.random.default_rng(seed)
    start, out = HnefataflEnv().reset()[0]["board"].reshape(-1).astype(np.int8), []
    kinds = (lambda: HISTORICAL, lambda: COPENHAGEN, lambda: playable(random_rules(rng)))
    for kind, new_rules in enumerate(kinds):
        want = (number + kind) // 3
        found, game = [], 0
        while len(found) < want:
            rules, game = new_rules(), game + 1
            engine, agent = Engine(rules), SearchAgent(rules, depth=1, evaluation="points", epsilon=(0.1, 0.3, 0.6)[game % 3], seed=game)
            board, side = start.copy(), 0
            for _ in range(120):
                if not len(engine.legal(board, side)):
                    break
                if rng.random() < 0.1:
                    found.append((board.copy(), side, rules))
                if engine.play(board, side, agent.move(board, side)):
                    break
                side = 1 - side
        out += found[:want]
    return out


@unittest.skipIf(NODE is None, "node is not installed")
class PhoneNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        found = {version.id: version for version in self_play_versions()}
        cls.listed = run_js("""(T, X, _) => { require(process.argv[1] + '/models/index.js'); return self.TaflVersions; }""", None)
        cls.original = {v["id"]: found[v["id"]] for v in cls.listed if v["id"] in found}
        if not cls.original:
            raise unittest.SkipTest("the networks behind phone/models are not on this computer")
        cls.name = list(cls.original)[-1]
        cls.network, cls.config = load_network(cls.original[cls.name].path)
        cls.fast = FastNet(cls.network, workers=1)

    def model(self, kind="float16"):
        return pack(self.name, self.network, self.config, kind)

    def forest(self, places, simulations, twice=()):
        """What tree_search.Forest finds in each place, without noise."""
        forest = Forest(len(places), HISTORICAL, c_scale=self.config.get("c_scale", 0.25))
        for i, (_, _, rules) in enumerate(places):
            forest.set_rules(i, Rules.from_config(rules))
        for i, hashes in enumerate(twice):
            forest.set_twice(i, hashes)
        forest.start(np.stack([p[0] for p in places]), np.array([p[1] for p in places], np.int8), np.full(len(places), simulations, np.int32), 16, 0.0)
        self.fast.run(forest)
        forest.finished()
        o = forest.out
        return [{"move": int(o.action[i]), "exact": int(o.exact[i]), "value": float(o.value[i]),
                 "probs": dict(zip(o.actions[i][:o.count[i]].tolist(), o.probs[i][:o.count[i]].tolist()))} for i in range(len(places))]

    def compare(self, places, simulations):
        """Searches every place in both; returns the places where the moves differ, with why, and asserts that certain results agree."""
        jobs = [{"board": b.tolist(), "side": s, "rules": phone_rules(r)} for b, s, r in places]
        differ = []
        for i, (ours, theirs) in enumerate(zip(self.forest(places, simulations),
                                               run_js(SEARCH, {"model": self.model(), "jobs": jobs, "simulations": simulations}), strict=True)):
            self.assertEqual(ours["exact"], theirs["exact"], i)
            self.assertAlmostEqual(ours["value"], theirs["value"], delta=0.03, msg=i)
            self.assertEqual(set(ours["probs"]), set(theirs["moves"]), i)
            if ours["exact"] and len(set(ours["probs"].values())) == 1:
                continue  # decided at once: both draw one of these moves at random
            if ours["move"] != theirs["move"]:
                differ.append(f"position {i}: C {ours['move']}, page {theirs['move']}; the C search gives them "
                              f"{ours['probs'][ours['move']]:.3f} and {ours['probs'][theirs['move']]:.3f}")
        return differ

    def test_the_rules_reach_the_network_unchanged(self):
        rng = np.random.default_rng(3)
        shapes = [phone_rules(r) for r in (HISTORICAL, COPENHAGEN, OLD_PHONE)] + [SAVED_SHAPE, {**SAVED_SHAPE, "edgeHostile": True}, {}]
        shapes += [phone_rules(playable(random_rules(rng))) for _ in range(200)]
        theirs = run_js("(T, X, shapes) => shapes.map(r => Array.from(X.rulesVector(r)))", shapes)
        for shape, vector in zip(shapes, theirs, strict=True):
            self.assertEqual(Rules.from_config(rule_config_from_phone(shape)).vector().tolist(), vector, shape)

    def test_outputs_match(self):
        places = positions(210)
        rules = [Rules.from_config(r) for _, _, r in places]
        boards, players = np.stack([p[0] for p in places]), np.array([p[1] for p in places], np.int8)
        legal, count = legal_lists(boards, players, rules)
        logits, values = self.fast(boards, players, legal, count, rules)
        jobs = [{"board": b.tolist(), "side": s, "rules": phone_rules(r), "moves": legal[i, :count[i]].tolist()} for i, (b, s, r) in enumerate(places)]
        found = run_js("""(T, X, {models, jobs}) => models.map(m => {
            const net = X.decode(m);
            return jobs.map(({board, side, rules, moves}) => {
              const logits = new Float32Array(moves.length);
              const value = net.evaluate(Int8Array.from(board), side, rules, X.rulesVector(rules), moves, moves.length, logits);
              return [Array.from(logits), value];
            });
        })""", {"models": [self.model("float32"), self.model()], "jobs": jobs})
        for kind, theirs, most in zip(("32-bit weights", "16-bit weights"), found, (1e-4, 0.06), strict=True):
            score = max(np.abs(np.array(a) - logits[i, :count[i]]).max() for i, (a, _) in enumerate(theirs))
            value = max(abs(v - values[i]) for i, (_, v) in enumerate(theirs))
            print(f"\n{self.name}, {kind}: largest difference in {len(places)} positions: move scores {score:.2g}, value {value:.2g}", end="")
            self.assertLess(score, most)
            self.assertLess(value, most / 10)

    def test_the_first_idea_is_the_same(self):
        self.assertLessEqual(len(self.compare(positions(150, seed=2), 1)), 1)

    def test_the_search_picks_the_same_move(self):
        differ = self.compare(positions(SEARCHES, seed=3), 64)
        print(f"\n{self.name}, 64 positions ahead: the same move in {SEARCHES - len(differ)} of {SEARCHES} positions", *differ, sep="\n  ", end="")
        self.assertLessEqual(len(differ), max(1, SEARCHES // 20))

    def test_the_third_repetition(self):
        """Two moves there and back, twice: the attackers may repeat to win, and the defenders must not."""
        there_and_back = [0 * 121 + 3 * 121 + 2, 3 * 1331 + 5 * 121 + 37, 2 * 121 + 3, 3 * 1331 + 4 * 121 + 38]
        deviate = there_and_back + there_and_back[:3] + [5 * 1331 + 3 * 121 + 47, there_and_back[0], 4 * 1331 + 3 * 121 + 58]
        for rules in (HISTORICAL, COPENHAGEN):
            engine, places, twice, jobs = Engine(rules), [], [], []
            for moves in ((there_and_back * 2)[:7], deviate):
                board, side, seen = HnefataflEnv().reset()[0]["board"].reshape(-1).astype(np.int8), 0, {}
                seen[position_hash(board, side)] = 1
                for move in moves:
                    engine.play(board, side, move)
                    side = 1 - side
                    key = position_hash(board, side)
                    seen[key] = seen.get(key, 0) + 1
                places.append((board, side, rules))
                twice.append(sorted(key for key, times in seen.items() if times == 2))
                jobs.append({"board": board.tolist(), "side": side, "rules": phone_rules(rules), "moves": moves})
            defender, attacker = run_js(SEARCH, {"model": self.model(), "jobs": jobs, "simulations": 16})
            ours = self.forest(places, 16, twice)
            self.assertNotIn(there_and_back[3], defender["moves"])
            self.assertEqual(defender["move"], ours[0]["move"])
            self.assertEqual((attacker["move"], attacker["exact"]), (there_and_back[2], 1))
            self.assertEqual((ours[1]["move"], ours[1]["exact"]), (there_and_back[2], 1))

    def test_the_exported_files(self):
        self.assertEqual([v["round"] for v in self.listed], sorted(v["round"] for v in self.listed))
        for version in self.listed:
            path = os.path.join(PHONE, "models", version["file"])
            self.assertLess(os.path.getsize(path), 1_000_000)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            self.assertNotIn("/Users/", text)
            model = json.loads(text[text.index("] = ") + 4:].rstrip().rstrip(";"))
            if version["id"] in self.original:
                network, config = load_network(self.original[version["id"]].path)
                self.assertEqual(model, pack(version["id"], network, config))
        names = run_js("""(T, X, listed) => listed.map(v => { require(process.argv[1] + '/models/' + v.file); return X.decode(self.TaflModels[v.id]).name; })""", self.listed)
        self.assertEqual(names, [v["id"] for v in self.listed])

    def test_the_page_offers_both_kinds_of_opponent(self):
        with open(os.path.join(PHONE, "index.html"), encoding="utf-8") as f:
            page = f.read()
        for part in ('<script src="net.js"></script>', '<script src="models/index.js"></script>', 'data-v="easy"', 'data-v="medium"', 'data-v="hard"', 'data-v="self-play"',
                     '{ kind: "self-play", name: pendingNet, search: { kind: "gumbel", simulations: pendingLook } }'):
            self.assertIn(part, page)


if __name__ == "__main__":
    unittest.main()
