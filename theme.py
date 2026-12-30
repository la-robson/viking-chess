"""
The look shared by the two renderers: the pygame GUI (play_gui.py) and the GIF
renderer (visualiser.py). Keeping it here makes a replay GIF look like the
board you play on.

The style follows Lauren Robson's personal website: light paper, dark-green
ink, pixel-art headings, a robot and a sunflower. On the board the attackers
are garden mischief-makers (beetles, unless you pick someone else), the
defenders are garden helpers (robot gardeners) and the king is what they look
after (a sunflower).

The characters, the small marks on the board and the palette live in
characters.json, as text drawings with one character per pixel. The phone page
(phone/index.html) carries a copy of the same file, put there by
build_phone.py, so both versions of the game show the same pieces. The board
colours, sizes and pixel font are in this file. The helpers at the bottom
return plain numpy RGBA arrays, so neither renderer depends on the other's
drawing library.
"""
import json
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, "characters.json"), encoding="utf-8") as _file:
    ART = json.load(_file)

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

# The palette of the sprites: the letter used in the drawings -> its colour
LEGEND = ART["palette"]

# The website's own colours (the CSS variables in its style.css)
PAPER = LEGEND["p"]
INK = LEGEND["i"]
GREEN = LEGEND["G"]
MUTED = "#5c6b60"
LINE = "#cfdac8"
SUN = LEGEND["u"]
SUN_SOFT = LEGEND["e"]

# The colours of the website's pixel art (robot, sunflower, soil, water)
OUTLINE = LEGEND["o"]
SHELL = LEGEND["w"]
SHELL_SHADE = LEGEND["s"]
TRIM = LEGEND["t"]
GLOW = LEGEND["g"]
SCREEN = LEGEND["k"]
TREAD = LEGEND["d"]
LEAF = LEGEND["l"]
PETAL = LEGEND["y"]
PETAL_GOLD = LEGEND["Y"]
SEED = LEGEND["b"]
SEED_DARK = LEGEND["B"]
RUST = LEGEND["r"]
SOIL = LEGEND["n"]
WATER = LEGEND["a"]

# What each colour is used for
BACKGROUND = PAPER
TEXT = INK
TEXT_DIM = MUTED
ACCENT = GREEN
RULE = LINE                # dashed dividers
CARD = SHELL               # buttons and cards
CARD_SHADOW = LINE         # the hard shadow under buttons, cards and the board

LAWN = "#d6e6c9"           # board squares
LAWN_ALT = SHELL_SHADE     # every other square, slightly lighter
LAWN_TUFT = "#bfd6b1"      # a few blades of grass
HEDGE = GREEN              # the frame around the board
HEDGE_LEAF = "#2f8049"
HEDGE_EDGE = OUTLINE
CORNER = SUN_SOFT          # the corner squares: sunny spots the king runs to
CORNER_MARK = SUN
SUNNY = "#e4e3af"          # the edge squares, when the king escapes at the edge: lawn in the sun
SUNNY_ALT = "#ebe6b9"
SUNNY_RIM = SUN
THRONE = SOIL              # the centre square: the sunflower's soil
THRONE_MARK = SEED

LAST_MOVE = SUN_SOFT
LAST_MOVE_EDGE = SUN
SELECTED = GLOW
SELECTED_EDGE = GREEN
WIN = GREEN
LOSS = RUST
DRAW = PETAL_GOLD
CONFETTI = [PETAL, PETAL_GOLD, LEAF, GLOW, WATER, TRIM]

RESTRICTED = [(0, 0), (0, 10), (10, 0), (10, 10), (5, 5)]
THRONE_SQUARE = (5, 5)

# ---------------------------------------------------------------------------
# Sizes, in drawn pixels ("units"). A renderer shows each unit as a block of
# screen pixels: 3 x 3 in the GUI, 2 x 2 in the GIF.
# ---------------------------------------------------------------------------

SQUARE_UNITS = 20          # one board square
FRAME_UNITS = 10           # the hedge around the squares


# ---------------------------------------------------------------------------
# Characters and other sprites, read from characters.json
# ---------------------------------------------------------------------------

ATTACKER, DEFENDER, KING = 1, 2, 3
SIDE_OF = {ATTACKER: "attacker", DEFENDER: "defender", KING: "king"}

CHARACTERS = ART["characters"]
DEFAULT_CAST = dict(ART["defaults"])

# The character that stands for each piece. use_cast() changes it.
PIECE_SPRITES = {kind: DEFAULT_CAST[side] for kind, side in SIDE_OF.items()}

# Every drawing by name: the characters, and the shadow, sprout and sun marks
SPRITES = {name: "\n".join(entry["sprite"]) for name, entry in CHARACTERS.items()}
SPRITES.update({name: "\n".join(rows) for name, rows in ART["props"].items()})

# Faces: small patches drawn over a sprite at (column, row) to change its expression.
FACES = {(name, mood): (face["left"], face["top"], face["rows"])
         for name, entry in CHARACTERS.items() for mood, face in entry["faces"].items()}

# Colour of the one-pixel outline added around a sprite. The kings have one: it
# makes them a little larger than the other pieces and rims them in gold.
SPRITE_OUTLINES = {name: LEGEND[entry["outline"]] for name, entry in CHARACTERS.items() if "outline" in entry}


# ---------------------------------------------------------------------------
# Choosing the characters
# ---------------------------------------------------------------------------

# Where the desktop game remembers the chosen characters (not under version control)
SETTINGS_FILE = os.path.join(HERE, "gui_settings.json")


def roster(side):
    """The names of the characters that can play `side`: "attacker", "defender" or "king"."""
    return [name for name, entry in CHARACTERS.items() if entry["side"] == side]


def valid_cast(choice):
    """`choice` ({"attacker": name, ...}) with the default wherever a name is missing or does not fit the side."""
    choice = choice if isinstance(choice, dict) else {}
    cast = {}
    for side, default in DEFAULT_CAST.items():
        name = choice.get(side)
        cast[side] = name if isinstance(name, str) and name in roster(side) else default
    return cast


def current_cast():
    return {side: PIECE_SPRITES[kind] for kind, side in SIDE_OF.items()}


def use_cast(choice):
    """Makes the characters in `choice` stand for the pieces from now on. Returns the cast in use."""
    cast = valid_cast(choice)
    for kind, side in SIDE_OF.items():
        PIECE_SPRITES[kind] = cast[side]
    return cast


def random_cast(rng=random):
    """A random cast that differs from the current one."""
    while True:
        cast = {side: rng.choice(roster(side)) for side in DEFAULT_CAST}
        if cast != current_cast():
            return cast


def _read_settings(path):
    try:
        with open(path, encoding="utf-8") as f:
            settings = json.load(f)
    except (OSError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def load_cast(path=SETTINGS_FILE):
    """The saved characters, or the defaults if the file is missing, damaged or names unknown characters."""
    return valid_cast(_read_settings(path).get("characters"))


def save_setting(key, value, path=SETTINGS_FILE):
    """Remembers one setting and keeps the others. Returns False if the file could not be written."""
    settings = _read_settings(path)
    settings[key] = value
    try:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
        os.replace(path + ".tmp", path)   # so a crash cannot leave half a file behind
    except OSError:
        return False
    return True


def load_setting(key, path=SETTINGS_FILE):
    """A saved setting, or None."""
    return _read_settings(path).get(key)


def save_cast(choice, path=SETTINGS_FILE):
    """Remembers the characters for next time. Returns False if the file could not be written."""
    return save_setting("characters", valid_cast(choice), path)


def piece_name(kind, many=False):
    """What to call a piece in a sentence: "beetle", "beetles", "Viking gnome"."""
    entry = CHARACTERS[PIECE_SPRITES[kind]]
    return entry["many"] if many and "many" in entry else entry["one"]


# ---------------------------------------------------------------------------
# Pixel font: the glyphs of the website's "Sprout Pixel" typeface, '#' = ink.
# Seven rows sit above the baseline; letters with descenders have two more.
# ---------------------------------------------------------------------------

FONT_ROWS = 9              # rows in a line of text, descenders included
FONT_CAP_ROWS = 7

GLYPHS = {
    ' ': '.../.../.../.../.../.../...',
    '!': '#/#/#/#/#/./#',
    '"': '#.#/#.#/.../.../.../.../...',
    '#': '.#.#./.#.#./#####/.#.#./#####/.#.#./.#.#.',
    '$': '..#../.####/#.#../.###./..#.#/####./..#..',
    '%': '##..#/##..#/...#./..#../.#.../#..##/#..##',
    '&': '.##../#..#./#.#../.#.../#.#.#/#..#./.##.#',
    "'": '#/#/././././.',
    '(': '.#/#./#./#./#./#./.#',
    ')': '#./.#/.#/.#/.#/.#/#.',
    '*': '.../#.#/.#./#.#/.../.../...',
    '+': '...../...../..#../..#../#####/..#../..#..',
    ',': '../../../../../../.#/#.',
    '-': '.../.../.../.../###/.../...',
    '.': '././././././#',
    '/': '..#/..#/.#./.#./.#./#../#..',
    '0': '.###./#...#/#..##/#.#.#/##..#/#...#/.###.',
    '1': '..#../.##../..#../..#../..#../..#../.###.',
    '2': '.###./#...#/....#/...#./..#../.#.../#####',
    '3': '.###./#...#/....#/..##./....#/#...#/.###.',
    '4': '...#./..##./.#.#./#..#./#####/...#./...#.',
    '5': '#####/#..../####./....#/....#/#...#/.###.',
    '6': '..##./.#.../#..../####./#...#/#...#/.###.',
    '7': '#####/....#/...#./..#../..#../..#../..#..',
    '8': '.###./#...#/#...#/.###./#...#/#...#/.###.',
    '9': '.###./#...#/#...#/.####/....#/...#./.##..',
    ':': './././#/././#',
    ';': '../../../.#/../../.#/#.',
    '<': '.../.../..#/.#./#../.#./..#',
    '=': '...../...../...../#####/...../#####/.....',
    '>': '.../.../#../.#./..#/.#./#..',
    '?': '.###./#...#/....#/...#./..#../...../..#..',
    '@': '.###./#...#/#.###/#.#.#/#.###/#..../.###.',
    'A': '.###./#...#/#...#/#####/#...#/#...#/#...#',
    'B': '####./#...#/#...#/####./#...#/#...#/####.',
    'C': '.###./#...#/#..../#..../#..../#...#/.###.',
    'D': '####./#...#/#...#/#...#/#...#/#...#/####.',
    'E': '#####/#..../#..../####./#..../#..../#####',
    'F': '#####/#..../#..../####./#..../#..../#....',
    'G': '.###./#...#/#..../#.###/#...#/#...#/.###.',
    'H': '#...#/#...#/#...#/#####/#...#/#...#/#...#',
    'I': '###/.#./.#./.#./.#./.#./###',
    'J': '..###/...#./...#./...#./...#./#..#./.##..',
    'K': '#...#/#..#./#.#../##.../#.#../#..#./#...#',
    'L': '#..../#..../#..../#..../#..../#..../#####',
    'M': '#...#/##.##/#.#.#/#.#.#/#...#/#...#/#...#',
    'N': '#...#/#...#/##..#/#.#.#/#..##/#...#/#...#',
    'O': '.###./#...#/#...#/#...#/#...#/#...#/.###.',
    'P': '####./#...#/#...#/####./#..../#..../#....',
    'Q': '.###./#...#/#...#/#...#/#.#.#/#..#./.##.#',
    'R': '####./#...#/#...#/####./#.#../#..#./#...#',
    'S': '.###./#...#/#..../.###./....#/#...#/.###.',
    'T': '#####/..#../..#../..#../..#../..#../..#..',
    'U': '#...#/#...#/#...#/#...#/#...#/#...#/.###.',
    'V': '#...#/#...#/#...#/#...#/#...#/.#.#./..#..',
    'W': '#...#/#...#/#...#/#.#.#/#.#.#/##.##/#...#',
    'X': '#...#/#...#/.#.#./..#../.#.#./#...#/#...#',
    'Y': '#...#/#...#/.#.#./..#../..#../..#../..#..',
    'Z': '#####/....#/...#./..#../.#.../#..../#####',
    '[': '##/#./#./#./#./#./##',
    '\\': '#../#../.#./.#./.#./..#/..#',
    ']': '##/.#/.#/.#/.#/.#/##',
    '^': '.#./#.#/.../.../.../.../...',
    '_': '...../...../...../...../...../...../...../#####',
    '`': '#./.#/../../../../..',
    'a': '...../...../.###./....#/.####/#...#/.####',
    'b': '#..../#..../#.##./##..#/#...#/#...#/####.',
    'c': '..../..../.###/#.../#.../#.../.###',
    'd': '....#/....#/.##.#/#..##/#...#/#...#/.####',
    'e': '...../...../.###./#...#/#####/#..../.###.',
    'f': '..##/.#../###./.#../.#../.#../.#..',
    'g': '...../...../.####/#...#/#...#/#...#/.####/....#/.###.',
    'h': '#..../#..../#.##./##..#/#...#/#...#/#...#',
    'i': '#/./#/#/#/#/#',
    'j': '..#/.../..#/..#/..#/..#/..#/#.#/.#.',
    'k': '#.../#.../#..#/#.#./##../#.#./#..#',
    'l': '#./#./#./#./#./#./.#',
    'm': '...../...../##.#./#.#.#/#.#.#/#.#.#/#.#.#',
    'n': '...../...../#.##./##..#/#...#/#...#/#...#',
    'o': '...../...../.###./#...#/#...#/#...#/.###.',
    'p': '...../...../#.##./##..#/#...#/#...#/####./#..../#....',
    'q': '...../...../.##.#/#..##/#...#/#...#/.####/....#/....#',
    'r': '..../..../#.##/##../#.../#.../#...',
    's': '...../...../.####/#..../.###./....#/####.',
    't': '.#../.#../####/.#../.#../.#../..##',
    'u': '...../...../#...#/#...#/#...#/#..##/.##.#',
    'v': '...../...../#...#/#...#/#...#/.#.#./..#..',
    'w': '...../...../#...#/#...#/#.#.#/#.#.#/.#.#.',
    'x': '...../...../#...#/.#.#./..#../.#.#./#...#',
    'y': '...../...../#...#/#...#/#...#/#...#/.####/....#/.###.',
    'z': '...../...../#####/...#./..#../.#.../#####',
    '{': '..#/.#./.#./#../.#./.#./..#',
    '|': '#/#/#/#/#/#/#',
    '}': '#../.#./.#./..#/.#./.#./#..',
    '~': '...../...../...../.#.../#.#.#/...#./.....',
    '·': '././././#/./.',
    '×': '.../.../.../#.#/.#./#.#/...',
    '←': '....../....../..#.../.#..../######/.#..../..#...',
    '→': '....../....../...#../....#./######/....#./...#..',
    '▶': '.../.../#../##./###/##./#..',
    '♥': '...../...../.#.#./#####/#####/.###./..#..',
    '…': '...../...../...../...../...../...../#.#.#',
}


# ---------------------------------------------------------------------------
# Helpers. Images are numpy arrays of shape (height, width, 4), RGBA, uint8.
# ---------------------------------------------------------------------------

def hex_to_rgb(colour):
    """'#RRGGBB' -> (r, g, b) with 0-255 integers. An (r, g, b) tuple is returned as it is."""
    if not isinstance(colour, str):
        return tuple(colour)
    colour = colour.lstrip("#")
    return tuple(int(colour[i:i + 2], 16) for i in (0, 2, 4))


def upscale(image, factor):
    """Each pixel becomes a `factor` x `factor` block: hard edges, no blurring."""
    if factor == 1:
        return image
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)


def _rows(drawing):
    rows = drawing.split()
    assert len({len(row) for row in rows}) == 1, "sprite rows differ in width"
    return rows


def _paint(rows):
    image = np.zeros((len(rows), len(rows[0]), 4), dtype=np.uint8)
    for y, row in enumerate(rows):
        for x, char in enumerate(row):
            if char != ".":
                image[y, x] = (*hex_to_rgb(LEGEND[char]), 255)
    return image


_SPRITE_CACHE = {}


def sprite(name, mood=None, scale=1):
    """
    The sprite `name` as an RGBA array. `mood` picks an expression for a piece:
    None, "blink", "happy" or "dizzy".
    """
    key = (name, mood, scale)
    if key not in _SPRITE_CACHE:
        rows = [list(row) for row in _rows(SPRITES[name])]
        if mood is not None and (name, mood) in FACES:
            left, top, patch = FACES[(name, mood)]
            for dy, patch_row in enumerate(patch):
                rows[top + dy][left:left + len(patch_row)] = patch_row
        image = _paint(rows)
        if name in SPRITE_OUTLINES:
            image = _outlined(image, hex_to_rgb(SPRITE_OUTLINES[name]))
        _SPRITE_CACHE[key] = upscale(image, scale)
    return _SPRITE_CACHE[key]


def _outlined(image, colour):
    """Pads the sprite by one pixel and outlines its shape in `colour`."""
    padded = np.zeros((image.shape[0] + 2, image.shape[1] + 2, 4), dtype=np.uint8)
    padded[1:-1, 1:-1] = image
    solid = padded[..., 3] > 0
    near = np.zeros_like(solid)
    near[1:, :] |= solid[:-1, :]
    near[:-1, :] |= solid[1:, :]
    near[:, 1:] |= solid[:, :-1]
    near[:, :-1] |= solid[:, 1:]
    padded[near & ~solid] = (*colour, 255)
    return padded


def piece_sprite(kind, mood=None, scale=1):
    """The sprite of a piece: `kind` is 1 (attacker), 2 (defender) or 3 (king)."""
    return sprite(PIECE_SPRITES[kind], mood, scale)


def text_width(text, scale=1):
    """Width in pixels of `text` set in the pixel font."""
    return max(0, sum(len(GLYPHS.get(char, GLYPHS["?"]).split("/")[0]) + 1 for char in text) - 1) * scale


def text_image(text, colour, scale=1):
    """`text` set in the pixel font in `colour` ('#RRGGBB'), as an RGBA array FONT_ROWS * scale high."""
    image = np.zeros((FONT_ROWS, max(1, text_width(text)), 4), dtype=np.uint8)
    ink = (*hex_to_rgb(colour), 255)
    x = 0
    for char in text:
        rows = GLYPHS.get(char, GLYPHS["?"]).split("/")
        for y, row in enumerate(rows):
            for dx, mark in enumerate(row):
                if mark == "#":
                    image[y, x + dx] = ink
        x += len(rows[0]) + 1
    return upscale(image, scale)


def blit(target, image, left, top, alpha=1.0):
    """Draws the RGBA `image` onto the RGBA array `target` with its top-left corner at (left, top)."""
    height, width = image.shape[:2]
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(target.shape[1], left + width), min(target.shape[0], top + height)
    if x0 >= x1 or y0 >= y1:
        return
    source = image[y0 - top:y1 - top, x0 - left:x1 - left].astype(np.float32)
    cover = source[..., 3:4] / 255.0 * alpha
    region = target[y0:y1, x0:x1].astype(np.float32)
    region[..., :3] = region[..., :3] * (1 - cover) + source[..., :3] * cover
    region[..., 3:4] = np.maximum(region[..., 3:4], cover * 255)
    target[y0:y1, x0:x1] = np.round(region).astype(np.uint8)


def fill(target, left, top, width, height, colour, alpha=255):
    """Fills a rectangle of the RGBA array `target` with `colour` ('#RRGGBB')."""
    patch = np.zeros((height, width, 4), dtype=np.uint8)
    patch[...] = (*hex_to_rgb(colour), 255)
    blit(target, patch, left, top, alpha / 255.0)


def stepped_box(width, height, fill_colour, edge_colour, corner=2, edge=1):
    """
    A box whose corners are stepped off, pixel-style, like the boxes the website's
    robot is built from: an `edge_colour` outline `edge` pixels thick around
    `fill_colour`, or around nothing if `fill_colour` is None.
    """
    def mask(w, h, c):
        m = np.zeros((h, w), dtype=bool)
        for i in range(c + 1):
            m[c - i:h - (c - i), i:w - i] = True
        return m

    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[mask(width, height, corner)] = (*hex_to_rgb(edge_colour), 255)
    inner = mask(width - 2 * edge, height - 2 * edge, max(corner - 1, 0))
    inside = image[edge:height - edge, edge:width - edge]
    inside[inner] = (*hex_to_rgb(fill_colour), 255) if fill_colour is not None else (0, 0, 0, 0)
    return image


def board_image(escape="corner"):
    """
    The empty board at one pixel per unit: a hedge around an 11 x 11 lawn, the
    soil of the throne in the middle, and the sunny squares where the king
    escapes: the four corners, or with escape="edge" every square on the edge.
    """
    square, frame = SQUARE_UNITS, FRAME_UNITS
    grid = 11 * square
    full = grid + 2 * frame
    rng = np.random.default_rng(11)

    # Hedge, with a scatter of lighter leaves
    image = stepped_box(full, full, HEDGE, HEDGE_EDGE, corner=3)
    leaf = (*hex_to_rgb(HEDGE_LEAF), 255)
    for _ in range(150):
        along, across = int(rng.integers(3, full - 5)), int(rng.integers(2, frame - 4))
        side = int(rng.integers(4))
        x, y = [(along, across), (along, full - frame + across + 1), (across, along), (full - frame + across + 1, along)][side]
        image[y, x:x + 2] = leaf
        image[y + 1, x + 1] = leaf
    fill(image, frame - 1, frame - 1, grid + 2, grid + 2, HEDGE_EDGE)

    # Lawn
    for r in range(11):
        for c in range(11):
            sunny = escape == "edge" and (r in (0, 10) or c in (0, 10))
            colours = (SUNNY, SUNNY_ALT) if sunny else (LAWN, LAWN_ALT)
            fill(image, frame + c * square, frame + r * square, square, square, colours[(r + c) % 2])
    if escape == "edge":
        for along in (frame, frame + grid - 1):
            fill(image, frame, along, grid, 1, SUNNY_RIM)
            fill(image, along, frame, 1, grid, SUNNY_RIM)
    tuft = (*hex_to_rgb(LAWN_TUFT), 255)
    for _ in range(150):
        x, y = int(rng.integers(frame + 2, frame + grid - 3)), int(rng.integers(frame + 3, frame + grid - 2))
        image[y, x] = tuft
        image[y - 1, x + 1] = tuft
        image[y, x + 2] = tuft

    # Corners and throne
    for r, c in RESTRICTED if escape == "corner" else [THRONE_SQUARE]:
        x, y = frame + c * square, frame + r * square
        if (r, c) == THRONE_SQUARE:
            fill(image, x, y, square, square, THRONE)
            blit(image, stepped_box(square - 2, square - 2, None, THRONE_MARK, corner=1), x + 1, y + 1)
            speck = (*hex_to_rgb(THRONE_MARK), 255)
            for sx, sy in ((5, 6), (13, 5), (9, 10), (5, 14), (14, 13), (10, 15), (9, 4)):
                image[y + sy, x + sx:x + sx + 2] = speck
        else:
            fill(image, x, y, square, square, CORNER)
            blit(image, stepped_box(square - 2, square - 2, None, CORNER_MARK, corner=1), x + 1, y + 1)
            mark = sprite("sun")
            blit(image, mark, x + (square - mark.shape[1]) // 2, y + (square - mark.shape[0]) // 2)
    return image
