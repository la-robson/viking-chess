"""
Tests for the record of played games (game_log.py): writing, crashes, reading
several kinds of file, and checking the games against the rules.

Run with:  python -m unittest test_game_log
"""
import contextlib
import copy
import io
import json
import os
import tempfile
import unittest

import numpy as np

import game_log
from game import HnefataflEnv
from game_log import GameLog, load_games
from rules import COPENHAGEN, HISTORICAL, OLD_PHONE, OLD_TRAINING, RULE_SETS


def action(r1, c1, r2, c2):
    return r1 * 1331 + c1 * 121 + r2 * 11 + c2


class GameLogTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.path = os.path.join(self.folder, "games", "played.jsonl")

    def start(self, rule_config=None, human=1):
        env = HnefataflEnv(rule_config=rule_config)
        env.reset()
        return GameLog(env, human, {"kind": "random", "name": "random"}, "desktop-gui", self.path)

    def play(self, log, actions=None, plies=10_000, seed=0):
        """Plays the given actions, or random ones, until the game ends or `plies` are played."""
        rng, env = np.random.default_rng(seed), log.env
        for ply in range(plies if actions is None else len(actions)):
            choice = int(rng.choice(np.flatnonzero(env.valid_action_mask()))) if actions is None else actions[ply]
            by = "human" if env.current_player == log.record["humanPlayer"] else "ai"
            _, _, terminated, truncated, info = env.step(choice)
            log.step(choice, by, info, terminated, truncated)
            if terminated or truncated:
                break
        return log.record

    def shuffle(self, plies):
        """Moves that go back and forth for ever."""
        cycle = [action(0, 3, 0, 2), action(3, 5, 3, 4), action(0, 2, 0, 3), action(3, 4, 3, 5)]
        return [cycle[i % 4] for i in range(plies)]

    def lines(self, path=None):
        with open(path or self.path, encoding="utf-8") as f:
            return f.read().splitlines()

    def write(self, name, *objects):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(item) + "\n" for item in objects)
        return path

    # --- writing ---

    def test_finished_games_round_trip_under_several_rules(self):
        records = []
        for seed, rules in enumerate((None, HISTORICAL, COPENHAGEN, OLD_PHONE, OLD_TRAINING, {
                "edge_is_anvil": False, "corner_is_anvil": False, "king_capture_mode": "2_way_always"})):
            log = self.start(rules, human=seed % 2)
            records.append(copy.deepcopy(self.play(log, seed=seed)))
            log.close()    # changes nothing: the game is over
        games, problems = load_games(self.path)
        self.assertEqual(problems, [])
        self.assertEqual(games, records)
        self.assertEqual(len(self.lines()), 6)     # one line per game once it has ended
        for record in games:
            self.assertIn(record["result"]["reason"], ("king_captured", "king_escaped", "move_cap", "no_legal_moves", "repetition"))
            self.assertEqual(record["result"]["plies"], len(record["moves"]))
            self.assertEqual(record["endedAt"], record["updatedAt"])

    def test_record_has_the_phone_format(self):
        record = self.play(self.start(HISTORICAL), plies=3)
        phone_keys = {"v", "id", "startedAt", "updatedAt", "endedAt", "game", "start", "encoding", "rules", "humanPlayer",
                      "humanSide", "opponent", "coach", "hintsUsed", "moves", "takebacks", "result"}
        self.assertEqual(set(record) - phone_keys, {"source", "rule_config"})
        self.assertLessEqual(phone_keys, set(record))
        self.assertEqual((record["v"], record["encoding"], record["humanSide"]), (1, "r1*1331+c1*121+r2*11+c2", "defenders"))
        self.assertEqual([(m["p"], m["by"]) for m in record["moves"]], [(0, "ai"), (1, "human"), (0, "ai")])
        # PRESETS.historical in phone/engine.js (test_phone_rules.py compares them all)
        self.assertEqual(record["rules"], {
            "preset": "historical", "escape": "edge", "kingCapture": "2_way_outside_throne", "edgeHostile": "none",
            "cornersHostile": False, "thronePassable": False, "kingArmed": True, "encirclement": True, "shieldwall": False,
            "edgeFort": False, "repetition": "defenders_lose", "guardFalls": True, "maxPlies": 500})
        self.assertEqual({key: record["rule_config"][key] for key in HISTORICAL}, HISTORICAL)

    def test_recorded_defaults_are_the_environments(self):
        env, rules = HnefataflEnv(), game_log.RULE_DEFAULTS
        self.assertEqual(
            (rules["king_capture_mode"], rules["edge_is_anvil"], rules["corner_is_anvil"], rules["throne_is_passable"],
             rules["king_is_armed"], rules["sandwich_is_fatal"], rules["king_beside_throne_needs_all_sides"], rules["reward_mode"],
             rules["escape"] == "edge", rules["encirclement_wins"], rules["shieldwall"], rules["edge_fort_wins"], rules["repetition"]),
            (env.king_capture_mode, env.edge_is_anvil, env.corner_is_anvil, env.throne_is_passable,
             env.king_is_armed, env.sandwich_is_fatal, env.beside_throne_all_sides, env.reward_mode,
             env.escape_at_edge, env.encirclement_wins, env.shieldwall, env.edge_fort_wins, env.repetition))
        for options in RULE_SETS.values():
            self.assertLessEqual(set(options), set(rules))

    def test_unfinished_game_is_on_disk_after_every_move(self):
        log = self.start()
        for ply in range(1, 6):
            self.play(log, plies=1, seed=ply)
            games, problems = load_games(self.path)    # as if the program had been killed here
            self.assertEqual(problems, [])
            self.assertEqual((len(games), len(games[0]["moves"]), games[0]["result"]), (1, ply, None))

    def test_leaving_a_game_marks_it_as_abandoned(self):
        self.start().close()                            # no move was made: nothing to keep
        self.assertFalse(os.path.exists(self.path))
        log = self.start()
        self.play(log, plies=4)
        log.close()
        games, problems = load_games(self.path)
        self.assertEqual(problems, [])
        self.assertEqual(games[0]["result"], {"winner": None, "reason": "abandoned", "plies": 4})

    def test_move_limit(self):
        for mode, winner in (("legacy", None), ("attacker_v2", 1)):
            log = self.start({"reward_mode": mode})
            log.path = os.path.join(self.folder, mode + ".jsonl")
            log.failed = True                           # 500 plies: write only the end
            self.play(log, self.shuffle(499))
            log.failed = False
            self.play(log, self.shuffle(500)[499:])
            self.assertEqual(log.record["result"], {"winner": winner, "reason": "move_cap", "plies": 500})
            self.assertEqual(load_games(log.path)[1], [])

    def finish(self, rules, pieces, move, player=0):
        """Plays one move on a set-up board and returns the recorded result."""
        log = self.start(rules)
        log.env.board[:] = 0
        for square, piece in pieces.items():
            log.env.board[square] = piece
        log.env.current_player = player
        _, _, terminated, truncated, info = log.env.step(move)
        log.step(move, "human" if player == 1 else "ai", info, terminated, truncated)
        return log.record["result"]

    def test_each_way_of_winning_has_its_reason(self):
        ring = {(r, c): 1 for i in range(2, 9) for r, c in ((2, i), (8, i), (i, 2), (i, 8)) if (r, c) != (2, 5)}
        ring.update({(5, 5): 3, (4, 4): 2, (0, 5): 1})
        close = action(0, 5, 2, 5)
        self.assertEqual(self.finish(HISTORICAL, ring, close), {"winner": 0, "reason": "encircled", "plies": 1})
        self.assertIsNone(self.finish(OLD_PHONE, ring, close))
        fort = {(0, 4): 3, (0, 3): 2, (1, 4): 2, (0, 6): 2, (1, 9): 2, (9, 9): 1}
        self.assertEqual(self.finish(COPENHAGEN, fort, action(1, 9, 1, 5), 1), {"winner": 1, "reason": "edge_fort", "plies": 1})
        self.assertIsNone(self.finish(OLD_PHONE, fort, action(1, 9, 1, 5), 1))
        lone = {(5, 3): 3, (9, 9): 1, (8, 8): 2}
        self.assertEqual(self.finish(HISTORICAL, lone, action(5, 3, 5, 0), 1)["reason"], "king_escaped")
        self.assertIsNone(self.finish(COPENHAGEN, lone, action(5, 3, 5, 0), 1))
        self.assertEqual(self.finish(HISTORICAL, {(3, 3): 3, (3, 2): 1, (7, 4): 1, (8, 8): 2}, action(7, 4, 3, 4))["reason"], "king_captured")

    def test_third_repetition_is_recorded_and_checked(self):
        for rules, plies in ((HISTORICAL, 8), (COPENHAGEN, 8)):
            log = self.start(rules)
            self.play(log, self.shuffle(20))
            self.assertEqual(log.record["result"], {"winner": 0, "reason": "repetition", "plies": plies})
        games, problems = load_games(self.path)
        self.assertEqual((len(games), problems), (2, []))

    def test_player_without_a_legal_move_loses(self):
        log = self.start()
        log.env.board[:] = 0
        log.env.board[5, 5] = log.env.KING
        log.env.board[1, 0], log.env.board[3, 0] = log.env.DEFENDER, log.env.DEFENDER
        log.env.current_player = 0                      # the attackers have no piece left to move
        _, _, terminated, truncated, info = log.env.step(0)
        log.step(0, "ai", info, terminated, truncated)
        self.assertEqual(log.record["moves"], [])       # the placeholder is not a move
        self.assertEqual(log.record["result"], {"winner": 1, "reason": "no_legal_moves", "plies": 0})

    def test_crash_in_the_middle_of_a_write(self):
        crashed = self.start()
        self.play(crashed, plies=5)
        with open(self.path, "rb+") as f:               # the last line is cut short
            f.truncate(os.path.getsize(self.path) - 100)
        games, problems = load_games(self.path)
        self.assertEqual([len(game["moves"]) for game in games], [4])
        self.assertEqual([(p.line, p.id) for p in problems], [(5, None)])

        log = self.start()                              # the next game is not glued to the broken line
        self.play(log, plies=3)
        log.close()
        games, problems = load_games(self.path)
        self.assertEqual([len(game["moves"]) for game in games], [4, 3])
        self.assertEqual(len(problems), 1)
        self.assertEqual(len(self.lines()), 3)          # and what could not be read is still there

    def test_two_games_at_once_do_not_disturb_each_other(self):
        first, second = self.start(), self.start()
        for seed in range(4):
            self.play(first, plies=1, seed=seed)
            self.play(second, plies=1, seed=seed + 10)
        first.close()
        self.play(second, plies=1, seed=20)
        second.close()
        games, problems = load_games(self.path)
        self.assertEqual(problems, [])
        self.assertEqual({game["id"]: len(game["moves"]) for game in games}, {first.record["id"]: 4, second.record["id"]: 5})

    def test_a_disk_error_does_not_stop_the_game(self):
        open(os.path.join(self.folder, "games"), "w").close()    # a file where the folder should be
        messages = io.StringIO()
        with contextlib.redirect_stderr(messages):
            record = self.play(self.start(), plies=5)
        self.assertEqual(len(record["moves"]), 5)
        self.assertEqual(messages.getvalue().count("not being saved"), 1)

    # --- reading ---

    def phone_game(self, name="gphone1", updated=2000, **changes):
        # a4-a3 lies on a line the desktop rules would allow; the second move is legal nowhere
        return {"v": 1, "id": name, "startedAt": 1000, "updatedAt": updated, "endedAt": None, "game": "hnefatafl_11x11",
                "start": "standard_11x11", "rules": {"kingCapture": "4_way"}, "humanPlayer": 1, "humanSide": "defenders",
                "opponent": {"kind": "heuristic-js", "level": "hard"}, "coach": True, "hintsUsed": 0,
                "moves": [{"p": 0, "a": action(7, 0, 8, 0), "by": "ai", "t": 5}, {"p": 1, "a": 14640, "by": "human", "t": 9}],
                "takebacks": [], "result": None, **changes}

    def test_mixed_sources_and_duplicates(self):
        log = self.start()
        self.play(log, plies=6)
        log.close()
        desktop = log.record
        older = {**copy.deepcopy(desktop), "updatedAt": desktop["updatedAt"] - 50, "moves": desktop["moves"][:2], "result": None}
        done = {"winner": 1, "reason": "king_escaped", "plies": 2}
        export = self.write("export.jsonl.txt", self.phone_game(updated=3000, result=done), older)
        dump = self.write("dump.jsonl", {"id": "gphone1", "collection": "games", "data": self.phone_game(updated=2500)},
                          {"id": "gphone2", "data": self.phone_game("gphone2")})
        for paths in ([self.path, export, dump], [dump, export, self.path]):
            games, problems = load_games(paths)
            self.assertEqual(problems, [])              # phone games are not replayed under game.py
            by_id = {game["id"]: game for game in games}
            self.assertEqual(set(by_id), {"gphone1", "gphone2", desktop["id"]})
            self.assertEqual(by_id["gphone1"]["result"], done)
            self.assertEqual(by_id[desktop["id"]], desktop)
        self.assertEqual([game["id"] for game in games][-1], desktop["id"])    # ordered by start time

    def test_records_that_do_not_check_out_are_reported(self):
        played = (self.play(self.start(), seed=seed) for seed in range(20))
        good = copy.deepcopy(next(record for record in played if record["result"]["winner"] is not None))

        def broken(change):
            record = copy.deepcopy(good)
            change(record)
            return record

        cases = {
            "not legal": lambda r: r["moves"][2].update(a=14640),
            "other side's turn": lambda r: r["moves"].pop(1),
            "wrong side": lambda r: r["moves"][0].update(by="human"),
            "but the moves give": lambda r: r["result"].update(winner=1 - r["result"]["winner"]),
            "the game goes on": lambda r: r.update(moves=r["moves"][:4]),
            "but the game had ended": lambda r: r.update(result=None),
            "plies, but there are": lambda r: r["result"].update(plies=3),
            "after the game had ended": lambda r: r["moves"].append(r["moves"][1]),
            "malformed": lambda r: r.pop("rule_config"),
        }
        for message, change in cases.items():
            with self.subTest(message=message):
                record = broken(change)
                games, problems = load_games(self.write("broken.jsonl", record))
                self.assertEqual(games, [])
                self.assertEqual((len(problems), problems[0].id, problems[0].record), (1, good["id"], record))
                self.assertIn(message, problems[0].message)
        self.assertEqual(len(load_games(self.write("broken.jsonl", broken(cases["not legal"])), check=False)[0]), 1)

    def test_lines_that_are_not_games_are_reported(self):
        path = self.write("odd.jsonl", 5, {"data": "{"}, {"id": "x", "moves": [], "v": 2}, {"hello": 1})
        games, problems = load_games(path)
        self.assertEqual(games, [])
        self.assertEqual([problem.line for problem in problems], [1, 2, 3, 4])
        self.assertIn("version 2", problems[2].message)


if __name__ == "__main__":
    unittest.main()
