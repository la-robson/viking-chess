"""
Complete rule sets for 11x11 Hnefatafl, as rule_config dictionaries for game.py and
the C engine.

No full rules for 11x11 Hnefatafl survive. The fullest tafl rules from a time when the
game was still played are Carl Linnaeus's 1732 notes on Tablut, the 9x9 Sami version
(Ashton, "Linnaeus's Game of Tablut and its Relationship to the Ancient Viking Game
Hnefatafl", The Heroic Age 13, 2010: https://jemne.org/issues/13/ashton.php). The only
such description of an 11x11 game is Robert ap Ifan's paragraph on Welsh tawlbwrdd (1587):
12 against 24, capture between two, the king included, and a win if he "can go along the
line", where the page is damaged.

HISTORICAL is a reconstruction: Linnaeus's rules on the 11x11 board.
  - From his notes: the king is captured by two attackers in the open, by three beside the
    throne and by four on it, and he escapes at the edge. When he is on the throne with
    attackers on three sides, his man on the fourth side can be captured against him.
  - Read into them: that any edge square will do, that the king may capture and may return
    to the throne, that others may not cross it, that stepping between two enemies is safe,
    and that the edge of the board captures nothing.
  - Added from modern rules: attackers move first, the closed ring wins, and the defenders
    may not repeat a position three times (these follow
    https://aagenielsen.dk/historical_hnefatafl_rules.php).

COPENHAGEN is the modern tournament game (Nielsen, Bartley and Millar, 2012 onwards:
https://aagenielsen.dk/copenhagen_rules.php): escape in the corners, a king who must be
held on all four sides (or three beside the throne), and the shieldwall and edge-fort rules.

OLD_PHONE and OLD_TRAINING are what this project used before 22 December 2026. They let
the board edge help to capture, which no source supports.
"""

HISTORICAL = {
    "king_capture_mode": "2_way_outside_throne", "king_beside_throne_needs_all_sides": True, "king_is_armed": True,
    "escape": "edge", "edge_is_anvil": False, "corner_is_anvil": False, "throne_is_passable": False,
    "sandwich_is_fatal": False, "encirclement_wins": True, "shieldwall": False, "edge_fort_wins": False,
    "repetition": "defender_loses",
    "guard_falls_beside_king": True,
}
COPENHAGEN = {
    "king_capture_mode": "4_way", "king_beside_throne_needs_all_sides": True, "king_is_armed": True,
    "escape": "corner", "edge_is_anvil": False, "corner_is_anvil": True, "throne_is_passable": True,
    "sandwich_is_fatal": False, "encirclement_wins": True, "shieldwall": True, "edge_fort_wins": True,
    "repetition": "defender_loses",
    "guard_falls_beside_king": False,
}
OLD_PHONE = {
    "king_capture_mode": "2_way_outside_throne", "king_beside_throne_needs_all_sides": True, "king_is_armed": True,
    "escape": "corner", "edge_is_anvil": "king", "corner_is_anvil": True, "throne_is_passable": False,
    "sandwich_is_fatal": False, "encirclement_wins": False, "shieldwall": False, "edge_fort_wins": False,
    "repetition": "allowed",
    "guard_falls_beside_king": False,
}
OLD_TRAINING = {
    "king_capture_mode": "2_way_outside_throne", "king_beside_throne_needs_all_sides": False, "king_is_armed": False,
    "escape": "corner", "edge_is_anvil": True, "corner_is_anvil": True, "throne_is_passable": True,
    "sandwich_is_fatal": True, "encirclement_wins": False, "shieldwall": False, "edge_fort_wins": False,
    "repetition": "allowed",
    "guard_falls_beside_king": False,
}
RULE_SETS = {"historical": HISTORICAL, "copenhagen": COPENHAGEN, "old_phone": OLD_PHONE, "old_training": OLD_TRAINING}


def random_rules(rng):
    """
    A made-up but playable rule set, from a numpy Generator: training on many of these
    makes a network learn what each rule does rather than a few fixed games.
    """
    chance = lambda p: bool(rng.random() < p)
    corner = chance(0.5)
    return {
        "king_capture_mode": "4_way" if chance(0.4) else "2_way_outside_throne",
        "king_beside_throne_needs_all_sides": chance(0.8), "king_is_armed": chance(0.75),
        "escape": "corner" if corner else "edge", "corner_is_anvil": corner and chance(0.85),
        "edge_is_anvil": True if chance(0.08) else "king" if chance(0.12) else False,
        "throne_is_passable": chance(0.5), "sandwich_is_fatal": chance(0.1), "encirclement_wins": chance(0.7),
        "shieldwall": chance(0.4), "edge_fort_wins": corner and chance(0.4),
        "repetition": "defender_loses" if chance(0.8) else "allowed",
        "guard_falls_beside_king": chance(0.5),
    }
