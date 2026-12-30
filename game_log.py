"""
Keeps a record of every game played, so the games can be used as training data.

Each game is one JSON object on one line of games/played.jsonl, in the same
format as the phone page (phone/index.html) saves and exports, so both can be
read together:

    from game_log import load_games
    games, problems = load_games(["games/played.jsonl", "viking_games.jsonl.txt"])

    python game_log.py [files...]     # a summary, and any record that does not check out

The parts of a record: "moves" is a list of {"p": player (0 attackers,
1 defenders), "a": action index (r1*1331 + c1*121 + r2*11 + c2), "by": "human"
or "ai", "t": milliseconds since the start}; "result" is {"winner": 0, 1 or
null, "reason", "plies"}, or null if the program stopped in the middle of the
game. Desktop records add "source", the opponent's checkpoint and search
settings under "opponent", and the exact Python rules under "rule_config".

The record is written again after every move, as a new line at the end of the
file, so a crash or a closed window loses nothing. When a game ends the older
lines of the same game are removed. Readers keep the newest line of each game.
"""
import contextlib
import json
import os
import random
import sys
import time
from typing import NamedTuple, Optional

from game import HnefataflEnv
from rules import OLD_PHONE, RULE_SETS

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "games", "played.jsonl")
SIDES = ("attackers", "defenders")
NO_MOVE = 0   # the action the environment offers a player who has no legal move

# Every rule option with the environment's default, so that a record still says
# which rules were played if a default changes one day.
RULE_DEFAULTS = {
    "king_capture_mode": "4_way",
    "edge_is_anvil": True,
    "corner_is_anvil": True,
    "throne_is_passable": True,
    "king_is_armed": False,
    "sandwich_is_fatal": True,
    "king_beside_throne_needs_all_sides": False,
    "escape": "corner",
    "encirclement_wins": False,
    "shieldwall": False,
    "edge_fort_wins": False,
    "repetition": "allowed",
    "guard_falls_beside_king": False,
    "reward_mode": "legacy",      # with "attacker_v2" the move limit counts as a defender win
}


def full_rule_config(rule_config):
    return {**RULE_DEFAULTS, **(rule_config or {})}


def rule_set_name(rule_config):
    """The name of these rules in rules.py ("historical", "copenhagen", ...), or "custom"."""
    rules = full_rule_config(rule_config)
    return next((name for name, known in RULE_SETS.items() if all(rules[key] == value for key, value in known.items())), "custom")


def phone_rules(rule_config, max_plies=500):
    """
    The rules in the phone page's shape (PRESETS in phone/engine.js). Two desktop
    options have no phone equivalent, so do not judge a desktop game by "rules" alone:
    the phone plays as if sandwich_is_fatal were False and
    king_beside_throne_needs_all_sides True. They are in the record's rule_config.
    """
    rules = full_rule_config(rule_config)
    return {
        "preset": rule_set_name(rule_config),
        "escape": rules["escape"],
        "kingCapture": rules["king_capture_mode"],
        "edgeHostile": {True: "all", "king": "king"}.get(rules["edge_is_anvil"], "none"),
        "cornersHostile": rules["corner_is_anvil"],
        "thronePassable": rules["throne_is_passable"],
        "kingArmed": rules["king_is_armed"],
        "encirclement": rules["encirclement_wins"],
        "shieldwall": rules["shieldwall"],
        "edgeFort": rules["edge_fort_wins"],
        "repetition": "defenders_lose" if rules["repetition"] == "defender_loses" else "allowed",
        "guardFalls": rules["guard_falls_beside_king"],
        "maxPlies": max_plies,
    }


def rule_config_from_phone(rules):
    """
    The Python rule_config for the "rules" of a phone game. Games saved before 22
    December 2026 lack the newer keys and were played under OLD_PHONE's version of them.
    (In those games an unarmed king, "kingArmed": false, still captured when he moved.)
    """
    config = dict(OLD_PHONE)
    config.update({python: rules[phone] for phone, python in (
        ("escape", "escape"), ("kingCapture", "king_capture_mode"), ("cornersHostile", "corner_is_anvil"),
        ("thronePassable", "throne_is_passable"), ("kingArmed", "king_is_armed"), ("encirclement", "encirclement_wins"),
        ("shieldwall", "shieldwall"), ("edgeFort", "edge_fort_wins"), ("guardFalls", "guard_falls_beside_king")) if phone in rules})
    if "edgeHostile" in rules:
        config["edge_is_anvil"] = {"all": True, True: True, "king": "king"}.get(rules["edgeHostile"], False)
    config["repetition"] = "defender_loses" if rules.get("repetition") == "defenders_lose" else "allowed"
    return config


def _now():
    return int(time.time() * 1000)


def _new_id(now):
    digits, text = "0123456789abcdefghijklmnopqrstuvwxyz", ""
    while now:
        now, digit = divmod(now, 36)
        text = digits[digit] + text
    return "g" + text + "".join(random.SystemRandom().choice(digits) for _ in range(6))


def _stuck(env):
    """True if the player to move has no legal move."""
    return env.valid_action_mask()[NO_MOVE] == 1


def _outcome(env, info=None, terminated=False, truncated=False):
    """
    {"winner", "reason"} of the position after a step, or None if the game goes on.
    The reasons are the phone page's: king_captured, encircled, repetition, king_escaped,
    edge_fort, move_cap, no_legal_moves.
    """
    info = info or {}
    if terminated or truncated:
        if info.get("error") == "invalid_move":
            return {"winner": 1 - env.current_player, "reason": "no_legal_moves" if _stuck(env) else "illegal_move"}
        king = [(int(r), int(c)) for r, c in zip(*(env.board == env.KING).nonzero())]
        if info.get("is_attacker_win"):
            if not king:
                return {"winner": 0, "reason": "king_captured"}
            # The turn has not passed on, so the position is one with the other side to move.
            again = env.positions_seen.get((env.board.tobytes(), 1 - env.current_player), 0) >= 3
            return {"winner": 0, "reason": "repetition" if again else "encircled"}
        if info.get("is_defender_win"):
            r, c = king[0]
            on_edges = (r in (0, env.size - 1)) + (c in (0, env.size - 1))
            if on_edges == 2 or (on_edges and env.escape_at_edge):
                return {"winner": 1, "reason": "king_escaped"}
            return {"winner": 1, "reason": "move_cap" if env.current_step >= env.max_steps else "edge_fort"}
        return {"winner": None, "reason": "move_cap"}
    if _stuck(env):
        return {"winner": 1 - env.current_player, "reason": "no_legal_moves"}
    return None


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _lock(path):
    """Keeps two running games from writing to the file at the same moment (on systems with fcntl)."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    folder, name = os.path.split(path)
    with open(os.path.join(folder, f".{name}.lock"), "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _append(path, record):
    line = json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _lock(path), open(path, "ab+") as f:
        if f.seek(0, os.SEEK_END) > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":      # a crash cut the last line short: start on a fresh one
                line = b"\n" + line
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def tidy(path=DEFAULT_PATH):
    """Removes the superseded lines of each game. Lines that cannot be read are left as they are."""
    with _lock(path):
        with open(path, "rb") as f:
            lines = [line for line in f.read().split(b"\n") if line.strip()]
        newest, parsed = {}, []
        for number, line in enumerate(lines):
            try:
                record = json.loads(line)
                key, stamp = record["id"], (record.get("updatedAt") or 0, number)
            except (ValueError, KeyError, TypeError, AttributeError):
                key, stamp = None, None
            parsed.append((key, stamp))
            if key is not None and stamp >= newest.get(key, (-1, -1)):
                newest[key] = stamp
        kept = [line for line, (key, stamp) in zip(lines, parsed) if key is None or newest[key] == stamp]
        if len(kept) == len(lines):
            return
        with open(path + ".tmp", "wb") as f:
            f.write(b"\n".join(kept) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".tmp", path)


class GameLog:
    """
    The record of one game. Call step() after every env.step(), and close() when
    the game is left. If the disk cannot be written, it says so once and the game
    goes on without a record.
    """

    def __init__(self, env, human_player, opponent, source, path=DEFAULT_PATH):
        now = _now()
        self.env = env
        self.path = os.path.abspath(path)
        self.failed = False
        self.record = {
            "v": 1, "id": _new_id(now), "startedAt": now, "updatedAt": now, "endedAt": None,
            "game": "hnefatafl_11x11", "start": "standard_11x11", "encoding": "r1*1331+c1*121+r2*11+c2",
            "source": source,
            "rules": phone_rules(env.rule_config, env.max_steps),
            "rule_config": full_rule_config(env.rule_config),
            "humanPlayer": human_player, "humanSide": SIDES[human_player],
            "opponent": opponent,
            "coach": False, "hintsUsed": 0, "moves": [], "takebacks": [], "result": None,
        }

    def step(self, action, by, info, terminated, truncated, random_move=False):
        """Records the move just played by "human" or "ai", and the result if it ended the game."""
        record = self.record
        if record["result"] is not None:
            return
        if info.get("error") != "invalid_move":    # nothing was played: the player had no legal move
            # A side that won or lost stays the player to move; otherwise the turn has passed on.
            player = self.env.current_player if terminated or truncated else 1 - self.env.current_player
            move = {"p": int(player), "a": int(action), "by": by, "t": _now() - record["startedAt"]}
            if by == "ai":
                move["random"] = bool(random_move)
            record["moves"].append(move)
        self._end(_outcome(self.env, info, terminated, truncated))

    def close(self):
        """Leaves the game: marks it as abandoned if it was not finished."""
        if self.record["result"] is None and self.record["moves"]:
            self._end({"winner": None, "reason": "abandoned"})

    def _end(self, result):
        record = self.record
        record["updatedAt"] = max(_now(), record["updatedAt"] + 1)   # every version of a record is newer than the last
        if result is not None:
            record["result"] = {**result, "plies": len(record["moves"])}
            record["endedAt"] = record["updatedAt"]
        if not record["moves"] or self.failed:
            return
        try:
            _append(self.path, record)
            if result is not None:
                tidy(self.path)
        except OSError as error:
            self.failed = True
            print(f"This game is not being saved: {error}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

class Problem(NamedTuple):
    """A line that could not be used, and why."""
    path: str
    line: int
    id: Optional[str]
    message: str
    record: Optional[dict]

    def __str__(self):
        return f"{self.path}:{self.line}: {'game ' + self.id + ': ' if self.id else ''}{self.message}"


def check_game(record):
    """
    Replays a desktop game through HnefataflEnv under its own rule_config.
    Returns what is wrong with the record, or None if every move is legal and the
    result is the one the rules give.
    """
    try:
        env = HnefataflEnv(rule_config=record["rule_config"])
        env.reset()
        ended = None
        for number, move in enumerate(record["moves"], start=1):
            action, player = move["a"], move["p"]
            if ended is not None:
                return f"move {number} was played after the game had ended ({ended['reason']})"
            if player != env.current_player:
                return f"move {number} is by the {SIDES[player]}, but it is the other side's turn"
            if (move["by"] == "human") != (player == record["humanPlayer"]):
                return f"move {number} is marked as played by the wrong side"
            if not 0 <= action < env.size ** 4 or env.valid_action_mask()[action] != 1 or _stuck(env):
                return f"move {number} (action {action}) is not legal"
            _, _, terminated, truncated, info = env.step(action)
            ended = _outcome(env, info, terminated, truncated)
        result = record["result"]
        if result is None or result["reason"] == "abandoned":
            if ended is not None:
                return f"recorded as {'abandoned' if result else 'unfinished'}, but the game had ended ({ended['reason']})"
            if result is not None and result["winner"] is not None:
                return "recorded as abandoned, but with a winner"
        elif ended is None:
            return f"recorded as {result['reason']}, but the game goes on after the last move"
        elif (result["winner"], result["reason"]) != (ended["winner"], ended["reason"]):
            return (f"recorded result {result['winner']} ({result['reason']}), "
                    f"but the moves give {ended['winner']} ({ended['reason']})")
        if result is not None and result["plies"] != len(record["moves"]):
            return f"recorded as {result['plies']} plies, but there are {len(record['moves'])} moves"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
        return f"incomplete or malformed record ({type(error).__name__}: {error})"
    return None


def _read_line(line):
    """The game on one line: a record as it is, or a database document with the record under "data"."""
    try:
        record = json.loads(line)
    except ValueError:
        return None, "not readable as JSON (cut short?)"
    if isinstance(record, dict) and "moves" not in record and "data" in record:
        record = record["data"]
        if isinstance(record, str):
            try:
                record = json.loads(record)
            except ValueError:
                return None, '"data" is not readable as JSON'
    if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not isinstance(record.get("moves"), list):
        return None, "not a game record"
    if record.get("v") != 1:
        return None, f"unknown record version {record.get('v')!r}"
    return record, None


def load_games(paths=DEFAULT_PATH, check=True):
    """
    Reads desktop logs, phone exports (.jsonl) and dumps of the phone page's
    database, in any mixture. Returns (games, problems), games ordered by start time.

    A game that appears more than once is kept in its newest version (updatedAt).
    With `check`, desktop games are replayed; one that does not check out is left
    out of `games` and reported in `problems`, record included. Phone games are
    loaded as they are: they are played under the phone's own rules engine.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    newest, problems = {}, []
    for path in map(os.fspath, paths):
        with open(path, "rb") as f:
            for number, raw in enumerate(f, start=1):
                if not raw.strip():
                    continue
                record, message = _read_line(raw.decode("utf-8", errors="replace"))
                if record is None:
                    problems.append(Problem(path, number, None, message, None))
                    continue
                known = newest.get(record["id"])
                if known is None or (record.get("updatedAt") or 0) >= (known[0].get("updatedAt") or 0):
                    newest[record["id"]] = (record, path, number)

    games = []
    for record, path, number in newest.values():
        message = check_game(record) if check and str(record.get("source", "")).startswith("desktop") else None
        if message is None:
            games.append(record)
        else:
            problems.append(Problem(path, number, record["id"], message, record))
    games.sort(key=lambda record: record.get("startedAt") or 0)
    return games, problems


def main():
    paths = sys.argv[1:] or [DEFAULT_PATH]
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        print("No such file: " + ", ".join(missing))
        return 1
    games, problems = load_games(paths)
    print(f"{len(games)} games, {sum(len(game['moves']) for game in games)} moves")
    counts = {}
    for game in games:
        result = game.get("result")
        key = (game.get("source", "phone"), result["reason"] if result else "unfinished")
        counts[key] = counts.get(key, 0) + 1
    for (source, reason), count in sorted(counts.items()):
        print(f"  {source:17} {reason:15} {count}")
    for problem in problems:
        print(f"PROBLEM  {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
