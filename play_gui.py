"""
Play Hnefatafl in a pygame window.

    python play_gui.py                      # historical rules, until you choose others in the menu
    python play_gui.py --rules copenhagen
    python play_gui.py --mcts_sims 0        # checkpoints play their policy without search

The menu offers the rule sets of rules.py. Under the historical and Copenhagen rules
the arrows (or the arrow keys) step through the opponents: the hand-written player,
then every saved version of the self-play network, oldest first. Click the line below
to change how many positions it looks at before each move. The first checkpoints
(train.py) only know the "Original" rules, and have a leaderboard there.

Click one of your pieces to see where it can go, then click a marked square.
Esc returns to the menu.

Every game is saved move by move to games/played.jsonl (see game_log.py), so it
can be used as training data.

The look comes from theme.py and follows Lauren Robson's website: light paper,
dark-green pixel headings, serif text, and pixel art. The attackers are garden
beetles, the defenders are robot gardeners and the king is their sunflower,
until you choose others with "Characters" in the menu; the choice is kept in
gui_settings.json. Everything on screen is drawn in code; the characters are
text drawings in characters.json, shown here at three screen pixels per drawn
pixel.
"""
import os
import argparse
import math
import random
import glob
import re
import json

import pygame
import numpy as np
import yaml

import theme
from game import HnefataflEnv
from sb3_contrib import MaskablePPO
from eval_elo import get_rule_id, calculate_elo, RandomAgent
from game_log import DEFAULT_PATH, GameLog
from play import REASONS, RULE_CHOICES, HandWrittenPlayer, SelfPlayPlayer, describe_rules, repeats, self_play_versions

# Initialise Pygame
pygame.init()
pygame.font.init()

# Layout
PIXEL = 3                 # screen pixels per drawn pixel of the board and its pieces
SQUARE_SIZE = theme.SQUARE_UNITS * PIXEL
BOARD_SIZE = 11
GRID_WIDTH = SQUARE_SIZE * BOARD_SIZE
FRAME_WIDTH = theme.FRAME_UNITS * PIXEL   # hedge around the grid; holds the coordinates
MARGIN = 20
HEADER_HEIGHT = 64
OFFSET_X = MARGIN + FRAME_WIDTH           # top-left corner of the playing grid
OFFSET_Y = HEADER_HEIGHT + FRAME_WIDTH

SIDE_PANEL_WIDTH = 250
PANEL_X = OFFSET_X + GRID_WIDTH + FRAME_WIDTH + MARGIN
PANEL_Y = HEADER_HEIGHT

WINDOW_WIDTH = PANEL_X + SIDE_PANEL_WIDTH + MARGIN
WINDOW_HEIGHT = OFFSET_Y + GRID_WIDTH + FRAME_WIDTH + MARGIN

# Captured pieces are shown as small pieces in two trays in the side panel.
MINI_SCALE = 2            # screen pixels per drawn pixel of a small piece
MINI_SIZE = 16 * MINI_SCALE
TRAY_COLUMNS = 7
TRAY_STEP = 35
TRAY_X = PANEL_X + 2
TRAY_Y = {"attackers": PANEL_Y + 292, "defenders": PANEL_Y + 454}

SLIDE_MS = 190            # time a piece takes to hop to its new square
CAPTURE_MS = 460          # time a captured piece takes to fly to its tray
SHADOW_OFFSET = 6         # the hard shadow under the board, cards and buttons

ATTACKER, DEFENDER, KING = theme.ATTACKER, theme.DEFENDER, theme.KING
ROLE_NAMES = {0: "Attackers", 1: "Defenders"}
ROLE_PIECES = {0: (ATTACKER,), 1: (DEFENDER, KING)}


def rgb(colour):
    return theme.hex_to_rgb(colour)


# Colours
PAPER = rgb(theme.BACKGROUND)
TEXT_COLOUR = rgb(theme.TEXT)
DIM_COLOUR = rgb(theme.TEXT_DIM)
ACCENT_COLOUR = rgb(theme.ACCENT)
RULE_COLOUR = rgb(theme.RULE)
WIN_COLOUR = rgb(theme.WIN)
LOSS_COLOUR = rgb(theme.LOSS)
DRAW_COLOUR = rgb(theme.DRAW)

# Reading text is set in Charter, as on the website (it ships with macOS); the
# other names are fallbacks, and pygame uses its default font if none is installed.
# Headings use the pixel font drawn in theme.py.
SERIF = "charter,georgia,palatino,timesnewroman"
FONT = pygame.font.SysFont(SERIF, 20, bold=True)
INFO_FONT = pygame.font.SysFont(SERIF, 17)
SMALL_FONT = pygame.font.SysFont(SERIF, 14)


# ---------------------------------------------------------------------------
# Artwork, built once from the drawings in theme.py
# ---------------------------------------------------------------------------

def to_surface(image):
    """A pygame surface from one of theme.py's RGBA arrays."""
    height, width = image.shape[:2]
    surface = pygame.image.frombuffer(np.ascontiguousarray(image).tobytes(), (width, height), "RGBA").copy()
    # Matching the window's pixel format makes drawing faster; it needs the window to exist.
    return surface.convert_alpha() if pygame.display.get_surface() is not None else surface


_SURFACES = {}


def cached(key, build):
    if key not in _SURFACES:
        _SURFACES[key] = build()
    return _SURFACES[key]


def sprite_surface(name, mood=None, scale=PIXEL):
    return cached(("sprite", name, mood, scale), lambda: to_surface(theme.sprite(name, mood, scale)))


def piece_surface(kind, mood=None, scale=PIXEL):
    return sprite_surface(theme.PIECE_SPRITES[kind], mood, scale)


def box_surface(width, height, fill, edge, corner=2):
    """A pixel-style box with stepped corners. `width` and `height` should be multiples of PIXEL."""
    return cached(("box", width, height, fill, edge, corner), lambda: to_surface(theme.upscale(
        theme.stepped_box(width // PIXEL, height // PIXEL, fill, edge, corner), PIXEL)))


def text_surface(text, colour, scale):
    return cached(("text", text, colour, scale), lambda: to_surface(theme.text_image(text, colour, scale)))


def build_board(escape):
    """The hedge, the lawn, the throne, the sunny squares where the king escapes, and the coordinates."""
    board = to_surface(theme.upscale(theme.board_image(escape), PIXEL))
    # Row and column numbers, matching the (row, column) coordinates used in the code
    for i in range(BOARD_SIZE):
        along = FRAME_WIDTH + i * SQUARE_SIZE + SQUARE_SIZE // 2
        far = FRAME_WIDTH + GRID_WIDTH + FRAME_WIDTH // 2
        for centre in ((along, FRAME_WIDTH // 2), (along, far), (FRAME_WIDTH // 2, along), (far, along)):
            draw_pixel_text(board, str(i), rgb(theme.LAWN_ALT), centre, 2, "center")
    return board


_ART = {}


def backdrop(escape="corner"):
    """
    The pre-rendered game background: paper, and the board on its hard shadow. It is
    built on first use, once for escape in the corners and once for escape at the edge.
    """
    if escape not in _ART:
        full = GRID_WIDTH + 2 * FRAME_WIDTH
        corner = (OFFSET_X - FRAME_WIDTH, OFFSET_Y - FRAME_WIDTH)
        surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        surface.fill(PAPER)
        shadow = box_surface(full, full, theme.CARD_SHADOW, theme.CARD_SHADOW, corner=3)
        surface.blit(shadow, (corner[0] + SHADOW_OFFSET, corner[1] + SHADOW_OFFSET))
        surface.blit(build_board(escape), corner)
        _ART[escape] = surface.convert() if pygame.display.get_surface() is not None else surface
    return _ART[escape]


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def square_rect(r, c):
    return pygame.Rect(OFFSET_X + c * SQUARE_SIZE, OFFSET_Y + r * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE)


def square_centre(r, c):
    return (OFFSET_X + c * SQUARE_SIZE + SQUARE_SIZE // 2, OFFSET_Y + r * SQUARE_SIZE + SQUARE_SIZE // 2)


def tray_slot(side, index):
    """Centre of the `index`-th captured piece in the 'attackers' or 'defenders' tray."""
    x = TRAY_X + (index % TRAY_COLUMNS) * TRAY_STEP + MINI_SIZE // 2
    y = TRAY_Y[side] + (index // TRAY_COLUMNS) * TRAY_STEP + MINI_SIZE // 2
    return x, y


def draw_text(screen, text, font, colour, position, anchor="topleft"):
    """Serif text."""
    surface = font.render(text, True, colour)
    rect = surface.get_rect(**{anchor: position})
    screen.blit(surface, rect)
    return rect


def draw_pixel_text(screen, text, colour, position, scale=2, anchor="topleft"):
    """
    Text in the pixel font. The anchor refers to the box around the capital
    letters, so descenders hang below it. Returns that box.
    """
    surface = text_surface(text, tuple(colour), scale)
    rect = pygame.Rect(0, 0, surface.get_width(), theme.FONT_CAP_ROWS * scale)
    setattr(rect, anchor, position)
    screen.blit(surface, rect.topleft)
    return rect


def fit_text(text, font, max_width):
    """Shortens `text` with an ellipsis so it fits in `max_width` pixels."""
    if font.size(text)[0] <= max_width:
        return text
    while len(text) > 1 and font.size(text + "...")[0] > max_width:
        text = text[:-1]
    return text + "..."


def fill_alpha(screen, rect, colour, alpha):
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    layer.fill((*colour, alpha))
    screen.blit(layer, rect.topleft)


def draw_dashes(screen, x1, x2, y, colour=RULE_COLOUR):
    """The website's dashed divider: 2 pixels on, 2 off, 2 high."""
    for x in range(x1, x2, 4):
        pygame.draw.rect(screen, colour, (x, y, min(2, x2 - x), 2))


def draw_dashed_border(screen, rect, colour, phase=0, dash=6, width=3):
    """A dashed outline just inside `rect`. Increasing `phase` walks the dashes clockwise round it."""
    def side(start, end, horizontal, fixed, shift):
        position = start
        while position < end:
            along = position - start + shift
            stop = min(end, position + dash - along % dash)
            if (along // dash) % 2 == 0:
                if horizontal:
                    pygame.draw.rect(screen, colour, (position, fixed, stop - position, width))
                else:
                    pygame.draw.rect(screen, colour, (fixed, position, width, stop - position))
            position = stop

    period = 2 * dash
    forward, backward = -phase % period, phase % period
    side(rect.left, rect.right, True, rect.top, forward)
    side(rect.top, rect.bottom, False, rect.right - width, forward)
    side(rect.left, rect.right, True, rect.bottom - width, backward)
    side(rect.top, rect.bottom, False, rect.left, backward)


def draw_heading(screen, text, x, y, right, colour=ACCENT_COLOUR, trailing=None):
    """A section heading as on the website: green pixel capitals, then a dashed rule to the right edge."""
    rect = draw_pixel_text(screen, text.upper(), colour, (x, y), 2)
    if trailing is not None:
        number = draw_pixel_text(screen, trailing, TEXT_COLOUR, (right, y), 2, "topright")
        right = number.left - 10
    if right - rect.right > 28:
        draw_dashes(screen, rect.right + 14, right, rect.centery - 1)
    return rect


def draw_piece(screen, kind, centre, mini=False, mood=None, lift=0, alpha=255, shadow=True):
    """A piece with its centre at `centre`, raised `lift` pixels above its shadow."""
    scale = MINI_SCALE if mini else PIXEL
    x, y = int(centre[0]), int(centre[1])
    if shadow and not mini:
        ground = sprite_surface("shadow", None, scale)
        ground.set_alpha(48)
        screen.blit(ground, ground.get_rect(center=(x, y + 7 * scale)))
    surface = piece_surface(kind, mood, scale)
    if alpha != 255:
        surface = surface.copy()
        surface.set_alpha(alpha)
    screen.blit(surface, surface.get_rect(center=(x, y - lift)))


def draw_card(screen, rect, fill=theme.CARD, edge=theme.OUTLINE, pressed=False, corner=2):
    """A box with a hard shadow. A pressed box sinks half-way into its shadow."""
    shadow = box_surface(rect.width, rect.height, theme.CARD_SHADOW, theme.CARD_SHADOW, corner)
    screen.blit(shadow, (rect.x + SHADOW_OFFSET, rect.y + SHADOW_OFFSET))
    shift = SHADOW_OFFSET // 2 if pressed else 0
    screen.blit(box_surface(rect.width, rect.height, fill, edge, corner), (rect.x + shift, rect.y + shift))
    return rect.move(shift, shift)


def draw_button(screen, rect, label, hover=False, primary=False, scale=2):
    """A button with a pixel-font label. It sinks into its shadow under the mouse."""
    if primary:
        fill, colour = (theme.LEAF if hover else theme.ACCENT), PAPER
    else:
        fill, colour = (theme.SUN_SOFT if hover else theme.CARD), TEXT_COLOUR
    face = draw_card(screen, rect, fill, pressed=hover)
    draw_pixel_text(screen, label, colour, face.center, scale, "center")
    return face


def ease_out(progress):
    progress = min(1.0, max(0.0, progress))
    return 1 - (1 - progress) ** 2


def blinking(r, c, now):
    """Pieces blink now and then, each to its own rhythm."""
    seed = r * BOARD_SIZE + c
    period = 2600 + (seed * 397) % 2700
    return (now + seed * 733) % period < 140


def bounce(now, phase=0, height=6, period=520):
    """A hop that repeats: pixels above the ground at time `now`."""
    return int(round(abs(math.sin((now + phase) * math.pi / period)) * height / PIXEL)) * PIXEL


# ---------------------------------------------------------------------------
# Game view
# ---------------------------------------------------------------------------

class GameView:
    """Everything the game screen needs to draw one frame."""

    def __init__(self, board, human_role, rule_config, opponent_label="Random player", opponent_elo=1000.0):
        self.board = board
        self.human_role = human_role
        self.rule_config = rule_config
        self.opponent_label = opponent_label
        self.opponent_elo = opponent_elo
        self.current_player = 0
        self.selected = None          # (row, col) of the piece the human picked up
        self.targets = []             # squares the selected piece may move to
        self.prev_move = None         # (r1, c1, r2, c2) of the last move
        self.captured_attackers = []
        self.captured_defenders = []
        self.animations = []          # captured pieces flying to their tray
        self.slide = None             # the piece currently hopping to its new square
        self.toast_until = 0
        self.toast = ""
        self.warned = None            # the losing repetition the human was warned about
        self.status = ""
        self.status_colour = TEXT_COLOUR
        self.result = None            # {"title", "detail", "colour"} once the game is over
        self.move_count = 0


PLAY_AGAIN_BTN = pygame.Rect(0, 0, 198, 48)
PLAY_AGAIN_BTN.center = (OFFSET_X + GRID_WIDTH // 2, OFFSET_Y + GRID_WIDTH // 2 + 72)


def draw_title(screen, position, scale, now, lines=("hnefatafl",), anchor="midleft"):
    """The title set like the name on the website: green pixel letters and a blinking block cursor."""
    x, y = position
    for i, line in enumerate(lines):
        rect = draw_pixel_text(screen, line, ACCENT_COLOUR, (x, y + i * 10 * scale), scale, anchor)
    if now % 1200 < 600:
        pygame.draw.rect(screen, ACCENT_COLOUR, (rect.right + 3 * scale, rect.top, 4 * scale, 7 * scale))


def draw_header(screen, status_text, colour=TEXT_COLOUR, now=0):
    draw_title(screen, (OFFSET_X - FRAME_WIDTH, HEADER_HEIGHT // 2), 3, now)
    width = theme.text_width(status_text, 2)
    if status_text.endswith("..."):
        # Three dots that fill in one after another while the opponent thinks
        status_text = status_text[:-3] + "." * (1 + (now // 350) % 3)
    left = OFFSET_X + GRID_WIDTH + FRAME_WIDTH - width
    rect = draw_pixel_text(screen, status_text, colour, (left, HEADER_HEIGHT // 2), 2, "midleft")
    pygame.draw.rect(screen, colour, (left - 20, rect.centery - 4, 8, 8))


def is_humans(view, piece):
    return piece in ROLE_PIECES[view.human_role]


def draw_board(screen, view, mouse_pos=None, now=0):
    """Highlights and pieces, drawn over the board in the background."""
    board = view.board
    hovered = square_at(mouse_pos) if mouse_pos is not None else None

    # Last move: the square the piece left, and the square it landed on
    if view.prev_move is not None:
        r1, c1, r2, c2 = view.prev_move
        fill_alpha(screen, square_rect(r1, c1), rgb(theme.LAST_MOVE), 120)
        fill_alpha(screen, square_rect(r2, c2), rgb(theme.LAST_MOVE), 215)
        draw_dashed_border(screen, square_rect(r2, c2), rgb(theme.LAST_MOVE_EDGE))

    # Selected piece and the squares it can reach
    if view.selected is not None:
        rect = square_rect(*view.selected)
        fill_alpha(screen, rect, rgb(theme.SELECTED), 235)
        draw_dashed_border(screen, rect, rgb(theme.SELECTED_EDGE), phase=now // 70)
        selected_kind = int(board[view.selected])
        sprout = sprite_surface("sprout")
        for r, c in view.targets:
            if (r, c) == hovered:
                fill_alpha(screen, square_rect(r, c), rgb(theme.SELECTED), 200)
                draw_dashed_border(screen, square_rect(r, c), rgb(theme.SELECTED_EDGE))
                if selected_kind:
                    draw_piece(screen, selected_kind, square_centre(r, c), alpha=120, shadow=False)
            else:
                screen.blit(sprout, sprout.get_rect(center=square_centre(r, c)))

    # Pieces. A piece that is still hopping is drawn at its position on the way.
    sliding_to = None
    if view.slide is not None:
        progress = (now - view.slide["start_time"]) / SLIDE_MS
        if progress >= 1.0:
            view.slide = None
        else:
            sliding_to = view.slide["to"]

    humans_turn = view.result is None and view.current_player == view.human_role and view.slide is None
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r, c] != 0 and (r, c) != sliding_to:
                kind = int(board[r, c])
                mood, lift = ("blink" if blinking(r, c, now) else None), 0
                if (r, c) == view.selected:
                    mood, lift = "happy", 2 * PIXEL
                elif (r, c) == hovered and humans_turn and is_humans(view, kind):
                    mood, lift = "happy", PIXEL
                draw_piece(screen, kind, square_centre(r, c), mood=mood, lift=lift)

    # Captured pieces stay on their square until the capturing piece has arrived.
    for animation in view.animations:
        if now < animation["start_time"] and not animation["is_mover"]:
            draw_piece(screen, animation["piece"], (animation["start_x"], animation["start_y"]))

    if view.slide is not None:
        progress = (now - view.slide["start_time"]) / SLIDE_MS
        p = ease_out(progress)
        (x1, y1), (x2, y2) = square_centre(*view.slide["from"]), square_centre(*view.slide["to"])
        hop = math.sin(math.pi * min(1.0, max(0.0, progress))) * 12
        draw_piece(screen, view.slide["piece"], (x1 + (x2 - x1) * p, y1 + (y2 - y1) * p), lift=int(hop))

    # A short message, such as "That is not a legal move"
    if now < view.toast_until:
        message = view.toast
        rect = pygame.Rect(0, 0, (theme.text_width(message, 2) + 36) // PIXEL * PIXEL, 36)
        rect.center = (OFFSET_X + GRID_WIDTH // 2, OFFSET_Y + GRID_WIDTH - 36)
        screen.blit(box_surface(rect.width, rect.height, theme.INK, theme.INK), rect.topleft)
        draw_pixel_text(screen, message, PAPER, rect.center, 2, "center")


def draw_role(screen, role, x, centre_y, mood=None):
    """The small pieces of a side followed by its name. Returns the x where the name ends."""
    for kind in ROLE_PIECES[role]:
        draw_piece(screen, kind, (x + MINI_SIZE // 2, centre_y), mini=True, mood=mood)
        x += MINI_SIZE + 2
    return draw_text(screen, ROLE_NAMES[role], FONT, TEXT_COLOUR, (x + 8, centre_y), "midleft").right


def draw_side_panel(screen, view, now=0):
    left, right = PANEL_X, PANEL_X + SIDE_PANEL_WIDTH
    top = PANEL_Y

    def heading(text, y, trailing=None):
        draw_heading(screen, text, left, top + y, right, trailing=trailing)

    heading("You", 2)
    draw_role(screen, view.human_role, left, top + 44)

    heading("Opponent", 78)
    draw_text(screen, fit_text(view.opponent_label, INFO_FONT, SIDE_PANEL_WIDTH), INFO_FONT, TEXT_COLOUR, (left, top + 100))
    draw_text(screen, f"Elo {view.opponent_elo:.0f}", SMALL_FONT, DIM_COLOUR, (left, top + 123))

    heading("To move", 158)
    mood = "blink" if (now // 400) % 6 == 0 else None
    draw_role(screen, view.current_player, left, top + 200, mood)
    attackers = int((view.board == ATTACKER).sum())
    defenders = int((view.board == DEFENDER).sum())
    draw_text(screen, f"Move {view.move_count + 1}  ·  {attackers} attackers  ·  {defenders} defenders",
              SMALL_FONT, DIM_COLOUR, (left, top + 226))

    for side, captured in (("attackers", view.captured_attackers), ("defenders", view.captured_defenders)):
        in_flight = sum(1 for a in view.animations if a["side"] == side)
        landed = len(captured) - in_flight
        heading(f"Captured {side}", TRAY_Y[side] - top - 26, trailing=str(landed))
        for i in range(landed):
            draw_piece(screen, captured[i], tray_slot(side, i), mini=True, mood="dizzy")

    heading("Rules", 560)
    for i, line in enumerate(describe_rules(view.rule_config)):
        draw_text(screen, line, SMALL_FONT, TEXT_COLOUR, (left, top + 581 + i * 18))
    draw_dashes(screen, left, right, top + 692)
    draw_text(screen, "Esc: back to the menu", SMALL_FONT, DIM_COLOUR, (left, top + 700))


def draw_animations(screen, view, now):
    """Captured pieces pop off the board and fly to their tray."""
    active = []
    for animation in view.animations:
        elapsed = now - animation["start_time"]
        progress = elapsed / animation["duration"]
        if progress >= 1.0:
            continue
        if progress >= 0.0:
            # A burst of petals and leaves where the piece was caught
            burst = elapsed / 380
            if burst < 1.0:
                reach = 16 + 34 * ease_out(burst)
                size = 9 if burst < 0.35 else (6 if burst < 0.7 else 3)
                for i in range(8):
                    angle = i * math.pi / 4 + 0.4
                    colour = rgb(theme.PETAL if i % 2 == 0 else theme.LEAF)
                    x = animation["start_x"] + math.cos(angle) * reach
                    y = animation["start_y"] + math.sin(angle) * reach
                    pygame.draw.rect(screen, colour, (int(x) - size // 2, int(y) - size // 2, size, size))
            p = ease_out(progress)
            x = animation["start_x"] + (animation["target_x"] - animation["start_x"]) * p
            y = animation["start_y"] + (animation["target_y"] - animation["start_y"]) * p
            y -= math.sin(math.pi * progress) * 40  # an arc, as if tossed
            draw_piece(screen, animation["piece"], (x, y), mini=p > 0.6, mood="dizzy", shadow=False)
        active.append(animation)
    view.animations = active


def draw_confetti(screen, elapsed):
    """Petals and leaves falling over the board for a few seconds after a win."""
    rng = random.Random(7)
    colours = [rgb(colour) for colour in theme.CONFETTI]
    top, bottom = HEADER_HEIGHT - 20, WINDOW_HEIGHT
    for _ in range(90):
        x = rng.uniform(OFFSET_X - FRAME_WIDTH, OFFSET_X + GRID_WIDTH + FRAME_WIDTH)
        delay, speed = rng.uniform(0, 2200), rng.uniform(150, 290)
        sway, swing = rng.uniform(6, 22), rng.uniform(300, 700)
        colour, size = rng.choice(colours), rng.choice((6, 6, 9))
        age = elapsed - delay
        if age < 0:
            continue
        y = top + speed * age / 1000
        if y > bottom:
            continue
        x += math.sin(age / swing) * sway
        pygame.draw.rect(screen, colour, (int(x) // PIXEL * PIXEL, int(y) // PIXEL * PIXEL, size, size if int(age / 160) % 2 else 3))


def draw_game_over(screen, view, mouse_pos=None, now=0):
    result = view.result
    since = result.setdefault("since", now)
    elapsed = now - since
    board_rect = pygame.Rect(OFFSET_X, OFFSET_Y, GRID_WIDTH, GRID_WIDTH)
    fill_alpha(screen, board_rect, PAPER, 110)
    if result.get("score", 1.0 if result["colour"] == WIN_COLOUR else 0.0) == 1.0:
        draw_confetti(screen, elapsed)

    card = pygame.Rect(0, 0, 420, 240)
    card.center = board_rect.center
    card.y -= max(0, 180 - elapsed) // 12 * PIXEL   # the card drops into place
    draw_card(screen, card, corner=3)

    # The winners hop either side of the title
    title = result["title"]
    if title.startswith("Attackers"):
        winners = (ATTACKER, ATTACKER)
    elif title.startswith("Defenders"):
        winners = (DEFENDER, KING)
    else:
        winners = ()
    for i, kind in enumerate(winners):
        x = card.x + 54 if i == 0 else card.right - 54
        draw_piece(screen, kind, (x, card.y + 64), mood="happy", lift=bounce(now, phase=i * 260, height=12))
    draw_pixel_text(screen, title, result["colour"], (card.centerx, card.y + 60), 3, "center")
    draw_dashes(screen, card.x + 30, card.right - 30, card.y + 100)
    if result.get("reason"):
        draw_text(screen, result["reason"], SMALL_FONT, DIM_COLOUR, (card.centerx, card.y + 119), "center")
    draw_text(screen, result["detail"], INFO_FONT, TEXT_COLOUR, (card.centerx, card.y + (141 if result.get("reason") else 126)), "center")
    button = PLAY_AGAIN_BTN.move(0, card.centery - board_rect.centery)
    hover = mouse_pos is not None and PLAY_AGAIN_BTN.collidepoint(mouse_pos)
    draw_button(screen, button, "Play again", hover, primary=True)


def draw_frame(screen, view, mouse_pos=None, now=0):
    """Draws the whole game screen."""
    view.animations = [a for a in view.animations if now < a["start_time"] + a["duration"]]
    screen.blit(backdrop(view.rule_config.get("escape", "corner")), (0, 0))
    draw_header(screen, view.status, view.status_colour, now)
    draw_board(screen, view, mouse_pos, now)
    draw_side_panel(screen, view, now)
    draw_animations(screen, view, now)
    if view.result is not None and not view.animations and view.slide is None:
        draw_game_over(screen, view, mouse_pos, now)


def square_at(position):
    """(row, col) under a window position, or None if it is off the grid."""
    x, y = position
    if OFFSET_X <= x < OFFSET_X + GRID_WIDTH and OFFSET_Y <= y < OFFSET_Y + GRID_WIDTH:
        return (y - OFFSET_Y) // SQUARE_SIZE, (x - OFFSET_X) // SQUARE_SIZE
    return None


def encode_action(r1, c1, r2, c2):
    return (r1 * (BOARD_SIZE**3)) + (c1 * (BOARD_SIZE**2)) + (r2 * BOARD_SIZE) + c2


def legal_targets(mask, r1, c1):
    """Squares the piece on (r1, c1) may move to, according to the action mask."""
    return [(r2, c2) for r2 in range(BOARD_SIZE) for c2 in range(BOARD_SIZE) if mask[encode_action(r1, c1, r2, c2)] == 1]


def process_step(env, action, r1, c1, r2, c2, view, now=None):
    """
    Plays `action` in the environment and queues the animations for it: the moving
    piece slides to its square, then anything captured flies to its tray.
    """
    if now is None:
        now = pygame.time.get_ticks()
    old_board = env.board.copy()
    obs, reward, terminated, truncated, info = env.step(action)
    view.board = env.board

    captured = []  # (row, col, piece, is_mover)
    for cap_r in range(BOARD_SIZE):
        for cap_c in range(BOARD_SIZE):
            if old_board[cap_r, cap_c] != 0:
                if old_board[cap_r, cap_c] != env.board[cap_r, cap_c]:
                    if (cap_r, cap_c) == (r1, c1):
                        # The mover left its square. If its destination is empty it was removed on arrival.
                        if env.board[r2, c2] == 0:
                            captured.append((r2, c2, int(old_board[cap_r, cap_c]), True))
                    else:
                        if env.board[cap_r, cap_c] == 0:
                            captured.append((cap_r, cap_c, int(old_board[cap_r, cap_c]), False))

    if info.get("error") == "invalid_move":
        # Nothing moved: the player had no legal move and the environment ended the game.
        view.selected, view.targets = None, []
        return obs, reward, terminated, truncated, info

    view.slide = {"piece": int(old_board[r1, c1]), "from": (r1, c1), "to": (r2, c2), "start_time": now}

    for cap_r, cap_c, piece, is_mover in captured:
        start_x, start_y = square_centre(cap_r, cap_c)
        if piece == ATTACKER:
            side, tray = "attackers", view.captured_attackers
        else:
            side, tray = "defenders", view.captured_defenders
        target_x, target_y = tray_slot(side, len(tray))
        tray.append(piece)

        view.animations.append({
            'piece': piece,
            'side': side,
            'is_mover': is_mover,
            'start_x': start_x,
            'start_y': start_y,
            'target_x': target_x,
            'target_y': target_y,
            'start_time': now + SLIDE_MS,
            'duration': CAPTURE_MS
        })

    view.prev_move = (r1, c1, r2, c2)
    view.selected = None
    view.targets = []
    view.move_count += 1
    view.current_player = obs["current_player"]
    return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# Opponents and Elo
# ---------------------------------------------------------------------------

def rule_key(rule_set, rule_config):
    """Where the ratings for these rules are kept in the Elo file."""
    return get_rule_id(rule_config) if rule_set == "old_training" else rule_set


def get_leaderboard(full_state, rule_config, role):
    rule_id = get_rule_id(rule_config)
    state = full_state.get(rule_id, {})
    agents = []
    for name, data in state.items():
        if data.get("role") == role and not name.startswith("human_"):
            agents.append((name, data))
    agents.sort(key=lambda x: x[1].get("elo", 1000.0), reverse=True)
    return agents


def agent_label(name):
    """A short display name for a leaderboard entry."""
    if name.startswith("random"):
        return "Random player"
    if name.startswith("hand_written"):
        return HandWrittenPlayer.LABEL
    if match := re.fullmatch(r"selfplay_\w+@(\d+)_(\d+)_\w+", name):
        return f"Self-play round {match[1]}, " + ("instinct" if match[2] == "1" else f"sees {match[2]}")
    label = os.path.basename(name)
    return label[:-4] if label.endswith(".zip") else label


def pick_opponent(full_elo_state, rule_config, role, rank_idx):
    """(name, path, elo) of the `rank_idx`-th ranked agent for `role`, or the random player."""
    leaderboard = get_leaderboard(full_elo_state, rule_config, role)
    if len(leaderboard) > 0:
        name, data = leaderboard[min(rank_idx, len(leaderboard) - 1)]
        return name, data["path"], data.get("elo", 1000.0)
    return "random", "random", 1000.0


def build_search(opponent_model, human_role, full_elo_state, rule_config, mcts_sims):
    """
    MCTS for the opponent's moves, or None if it cannot be built.

    The search needs a policy for both sides. The opponent's own model covers its
    side; the human's side is stood in for by the best-ranked checkpoint of the
    human's role, which is only used to guess the human's replies inside the search.
    """
    if mcts_sims <= 0:
        return None
    from mcts import MCTS
    human_role_name = "attacker" if human_role == 0 else "defender"
    candidates = [data.get("path") for _, data in get_leaderboard(full_elo_state, rule_config, human_role_name)]
    candidates = [path for path in candidates if path not in (None, "random", "human")]
    for path in candidates[:3]:
        try:
            stand_in = MaskablePPO.load(path, device="cpu")
        except Exception as e:
            print(f"Could not load {path} as the human-side model for MCTS: {e}")
            continue
        print(f"MCTS enabled ({mcts_sims} simulations); human-side model: {path}")
        if human_role == 0:
            return MCTS(stand_in, opponent_model)
        return MCTS(opponent_model, stand_in)
    print("MCTS disabled: no checkpoint of the human's role is available to model the human's replies.")
    return None


def record_result(full_elo_state, rule_id, human_agent_name, human_elo, opp_name, opp_path, opp_elo,
                  opponent_role_name, score, state_file):
    """Updates both Elo ratings after a game, saves the state file and returns (new Elo, change)."""
    new_human_elo, new_opp_elo = calculate_elo(human_elo, opp_elo, score)

    full_elo_state[rule_id][human_agent_name]["elo"] = new_human_elo
    full_elo_state[rule_id][human_agent_name]["games"] += 1

    if opp_name != "random":
        if opp_name not in full_elo_state[rule_id]:
            full_elo_state[rule_id][opp_name] = {"path": opp_path, "elo": opp_elo, "role": opponent_role_name, "games": 0}
        full_elo_state[rule_id][opp_name]["elo"] = new_opp_elo
        full_elo_state[rule_id][opp_name]["games"] += 1

    with open(state_file, "w") as f:
        json.dump(full_elo_state, f, indent=4)
    return new_human_elo, new_human_elo - human_elo


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------

KING_CAPTURE_MODES = ["4_way", "2_way_always", "2_way_outside_throne"]
KING_CAPTURE_LABELS = {
    "4_way": "enclosed on 4 sides",
    "2_way_always": "like any other piece",
    "2_way_outside_throne": "2 sides once off the throne",
}

EDGE_LABELS = {True: "yes", "king": "to the king only", False: "no"}

# Laid out like the website: a narrow left column with a little scene and the
# title, right-aligned, and a wide right column with the content.
MENU_SIDE_RIGHT = 300
MENU_X = 372
MENU_WIDTH = 618
MENU_RIGHT = MENU_X + MENU_WIDTH
MENU_Y = 44
RULE_CARDS = {name: pygame.Rect(MENU_X + i * 210, MENU_Y + 24, 198, 66) for i, name in enumerate(RULE_CHOICES)}
KING_BTN = pygame.Rect(MENU_X, MENU_Y + 104, MENU_WIDTH, 38)
EDGE_BTN = pygame.Rect(MENU_X, MENU_Y + 142, MENU_WIDTH, 38)
CORNER_BTN = pygame.Rect(MENU_X, MENU_Y + 180, MENU_WIDTH, 38)
RANK_LEFT_BTN = pygame.Rect(MENU_X, MENU_Y + 278, 45, 42)
RANK_RIGHT_BTN = pygame.Rect(MENU_RIGHT - 45, MENU_Y + 278, 45, 42)
LOOK_BTN = pygame.Rect(MENU_X + 120, MENU_Y + 300, MENU_WIDTH - 240, 26)
ATTACKER_BTN = pygame.Rect(MENU_X, MENU_Y + 384, MENU_WIDTH, 72)
DEFENDER_BTN = pygame.Rect(MENU_X, MENU_Y + 476, MENU_WIDTH, 72)
CHARACTERS_BTN = pygame.Rect(MENU_SIDE_RIGHT - 159, 598, 159, 42)
# What the other rule sets say, in the place of the three rules that can be changed for the checkpoints
RULE_ROWS = {
    "historical": (("The king escapes", "at any square on the edge"), ("The king is caught", "by 2, by 3 beside the throne, by 4 on it"),
                   ("Also", "a closed ring wins; defenders may not repeat a position 3 times")),
    "copenhagen": (("The king escapes", "in a corner, or in a fort on the edge"), ("The king is caught", "on all four sides"),
                   ("Also", "shieldwalls; a closed ring wins; defenders may not repeat 3 times")),
}

# The page where the characters are chosen: one row of cards for each side
PICK_Y = 84
PICK_ROWS = ((ATTACKER, "Attackers"), (DEFENDER, "Defenders"), (KING, "King"))
PICK_CARD = (114, 111)
PICK_GAP = 12
PICK_STEP = 183
SURPRISE_BTN = pygame.Rect(MENU_X, 658, 195, 48)
DONE_BTN = pygame.Rect(MENU_RIGHT - 120, 658, 120, 48)


HAND_WRITTEN = "hand-written"
LOOK_AHEAD = {1: "Plays the first move it thinks of", 64: "Looks at 64 positions before each move", 256: "Looks at 256 positions before each move"}


class Menu:
    """What has been chosen in the menu."""

    def __init__(self, trained_rules, rule_set="historical", versions=(), chosen=None, look_ahead=None):
        self.rule_set = rule_set if rule_set in RULE_CHOICES else "historical"
        self.trained_rules = dict(trained_rules)   # the rules for the checkpoints, which the menu can change
        self.rank = 0                              # the opponent's place on the leaderboard
        self.players = [None, *versions]           # for the other rules: the hand-written player, then self-play versions by age
        ids = [HAND_WRITTEN] + [v.id for v in versions]
        self.player = ids.index(chosen) if chosen in ids else len(ids) - 1
        self.look_ahead = look_ahead if look_ahead in LOOK_AHEAD else 64

    @property
    def trained(self):
        return self.rule_set == "old_training"

    @property
    def rule_config(self):
        return dict(self.trained_rules) if self.trained else dict(RULE_CHOICES[self.rule_set][2])

    @property
    def version(self):
        """The self-play version to play against, or None for another kind of opponent."""
        return None if self.trained else self.players[self.player]

    def step(self, by):
        """The next opponent up (1) or down (-1) the list."""
        if self.trained:
            self.rank = max(0, self.rank + by)
        else:
            self.player = min(max(0, self.player + by), len(self.players) - 1)
            theme.save_setting("opponent", self.version.id if self.version else HAND_WRITTEN)

    def step_look_ahead(self):
        choices = list(LOOK_AHEAD)
        self.look_ahead = choices[(choices.index(self.look_ahead) + 1) % len(choices)]
        theme.save_setting("look_ahead", self.look_ahead)

    def opponent(self, full_elo_state, role):
        """(name, path, elo) of the opponent playing `role`: a ranked checkpoint, a self-play version, or the hand-written player."""
        if self.trained:
            return pick_opponent(full_elo_state, self.trained_rules, role, self.rank)
        name = f"selfplay_{self.version.id}_{self.look_ahead}_{role}" if self.version else f"hand_written_{role}"
        return name, self.version.path if self.version else HAND_WRITTEN, full_elo_state.get(self.rule_set, {}).get(name, {}).get("elo", 1000.0)


def draw_menu_side(screen, now):
    """The left column: an attacker eyeing the king, a defender standing guard, and the title."""
    ground = 348
    scale = 4
    draw_dashes(screen, MENU_SIDE_RIGHT - 236, MENU_SIDE_RIGHT, ground)
    creep = int(math.sin(now / 900) * 2) * scale
    scene = (
        (ATTACKER, MENU_SIDE_RIGHT - 200 + creep, bounce(now, height=8, period=450), None, scale),
        (DEFENDER, MENU_SIDE_RIGHT - 112, 0, "blink" if blinking(3, 1, now) else ("happy" if (now // 2600) % 3 == 2 else None), 0),
        (KING, MENU_SIDE_RIGHT - 36, 0, "blink" if blinking(1, 4, now) else "happy", 0),
    )
    for kind, x, lift, mood, sink in scene:
        surface = piece_surface(kind, mood, scale)
        screen.blit(surface, surface.get_rect(midbottom=(x, ground - lift + sink)))
    draw_title(screen, (MENU_SIDE_RIGHT, ground + 30), 6, now, lines=("hnefa", "tafl"), anchor="topright")
    for i, line in enumerate(("The Viking game", "against the computer")):
        draw_text(screen, line, INFO_FONT, DIM_COLOUR, (MENU_SIDE_RIGHT, ground + 164 + i * 24), "topright")


def draw_menu(screen, menu, full_elo_state, mouse_pos=None, now=0):
    screen.fill(PAPER)
    draw_menu_side(screen, now)

    def hovering(rect):
        return mouse_pos is not None and rect.collidepoint(mouse_pos)

    draw_button(screen, CHARACTERS_BTN, "Characters", hovering(CHARACTERS_BTN))
    centre_x = MENU_X + MENU_WIDTH // 2
    rule_config = menu.rule_config

    # Rules: a card for each rule set, then what it says
    draw_heading(screen, "Rules", MENU_X, MENU_Y, MENU_RIGHT)
    for name, rect in RULE_CARDS.items():
        title, subtitle, _ = RULE_CHOICES[name]
        chosen, hover = menu.rule_set == name, hovering(rect)
        face = draw_card(screen, rect, theme.SELECTED if chosen else (theme.SUN_SOFT if hover else theme.CARD), pressed=chosen)
        draw_pixel_text(screen, title, TEXT_COLOUR, (face.centerx, face.y + 23), 2, "center")
        draw_text(screen, subtitle, SMALL_FONT, DIM_COLOUR, (face.centerx, face.y + 46), "center")
    if menu.trained:
        # Each row is a label and a value set like a link; click the row to change it
        rows = [
            (KING_BTN, "King is captured", KING_CAPTURE_LABELS.get(rule_config["king_capture_mode"], rule_config["king_capture_mode"])),
            (EDGE_BTN, "Board edge is hostile", EDGE_LABELS.get(rule_config["edge_is_anvil"], "no")),
            (CORNER_BTN, "Empty corners are hostile", "yes" if rule_config["corner_is_anvil"] else "no"),
        ]
        for rect, label, value in rows:
            hover = hovering(rect)
            if hover:
                fill_alpha(screen, rect.inflate(16, -4), rgb(theme.SUN_SOFT), 110)
            draw_text(screen, label, INFO_FONT, TEXT_COLOUR, (rect.x, rect.centery), "midleft")
            text = draw_pixel_text(screen, value, ACCENT_COLOUR, (rect.right, rect.centery), 2, "midright")
            pygame.draw.rect(screen, rgb(theme.SUN) if hover else ACCENT_COLOUR, (text.left, text.bottom + 4, text.width, 2 if hover else 1))
            draw_dashes(screen, rect.x, rect.right, rect.bottom - 1)
    else:
        for rect, (label, value) in zip((KING_BTN, EDGE_BTN, CORNER_BTN), RULE_ROWS[menu.rule_set]):
            draw_text(screen, label, INFO_FONT, DIM_COLOUR, (rect.x, rect.centery), "midleft")
            draw_text(screen, value, INFO_FONT, TEXT_COLOUR, (rect.right, rect.centery), "midright")
            draw_dashes(screen, rect.x, rect.right, rect.bottom - 1)

    # Opponent
    draw_heading(screen, "Opponent", MENU_X, MENU_Y + 246, MENU_RIGHT)
    for rect, symbol in ((RANK_LEFT_BTN, "\u2190"), (RANK_RIGHT_BTN, "\u2192")):
        draw_button(screen, rect, symbol, hovering(rect))
    if menu.trained:
        rank_text = "Strongest on the leaderboard" if menu.rank == 0 else f"Rank {menu.rank + 1} on the leaderboard"
        draw_text(screen, rank_text, INFO_FONT, TEXT_COLOUR, (centre_x, RANK_LEFT_BTN.centery), "center")
    elif menu.version is None:
        draw_text(screen, "The hand-written player", INFO_FONT, TEXT_COLOUR, (centre_x, MENU_Y + 287), "center")
        draw_text(screen, "Looks two moves ahead. The arrow on the right leads to the trained networks", SMALL_FONT, DIM_COLOUR, (centre_x, LOOK_BTN.centery), "center")
    else:
        version, newest = menu.version, menu.player == len(menu.players) - 1
        title = "Before self-play: it copied the hand-written player" if version.round == 0 else (
            f"Self-play, round {version.round} (run {version.run})" + (", the newest" if newest else ""))
        draw_text(screen, title, INFO_FONT, TEXT_COLOUR, (centre_x, MENU_Y + 287), "center")
        hover = hovering(LOOK_BTN)
        text = draw_text(screen, LOOK_AHEAD[menu.look_ahead], SMALL_FONT, ACCENT_COLOUR, (centre_x, LOOK_BTN.centery), "center")
        pygame.draw.rect(screen, rgb(theme.SUN) if hover else ACCENT_COLOUR, (text.left, text.bottom, text.width, 2 if hover else 1))

    # Role buttons, each naming the opponent you would face and your own rating
    draw_heading(screen, "Play", MENU_X, MENU_Y + 350, MENU_RIGHT)
    state = full_elo_state.get(rule_key(menu.rule_set, rule_config), {})
    for rect, role in ((ATTACKER_BTN, 0), (DEFENDER_BTN, 1)):
        hover = hovering(rect)
        face = draw_card(screen, rect, theme.SUN_SOFT if hover else theme.CARD, pressed=hover)
        kinds = (ATTACKER, ATTACKER) if role == 0 else (DEFENDER, KING)
        for i, kind in enumerate(kinds):
            lift = bounce(now, phase=i * 240, height=9, period=420) if hover else 0
            draw_piece(screen, kind, (face.x + 42 + i * 50, face.centery), mood="happy" if hover else None, lift=lift)
        opponent_role = "defender" if role == 0 else "attacker"
        opp_name, _, opp_elo = menu.opponent(full_elo_state, opponent_role)
        own_elo = state.get("human_attacker" if role == 0 else "human_defender", {}).get("elo", 1000.0)
        subtitle = fit_text(f"vs {agent_label(opp_name)} (Elo {opp_elo:.0f})  \u00b7  your Elo {own_elo:.0f}", SMALL_FONT, rect.width - 190)
        draw_text(screen, f"Play as {ROLE_NAMES[role]}", FONT, TEXT_COLOUR, (face.x + 130, face.centery - 11), "midleft")
        draw_text(screen, subtitle, SMALL_FONT, DIM_COLOUR, (face.x + 130, face.centery + 14), "midleft")
        draw_pixel_text(screen, "\u25b6", ACCENT_COLOUR, (face.right - 24, face.centery), 3, "midright")

    # Footer: a sunflower set into a dashed rule, as at the foot of the website
    rule_y = MENU_Y + 604
    draw_dashes(screen, MENU_X, centre_x - 30, rule_y)
    draw_dashes(screen, centre_x + 30, MENU_RIGHT, rule_y)
    flower = piece_surface(KING, None, 2)
    screen.blit(flower, flower.get_rect(center=(centre_x, rule_y + 1)))
    for i, line in enumerate((
        f"The {theme.piece_name(ATTACKER, True)} attack: they move first and try to trap the {theme.piece_name(KING)} king.",
        f"The {theme.piece_name(DEFENDER, True)} defend: they help the king reach {'any sunny square on the edge' if rule_config.get('escape') == 'edge' else 'one of the four sunny corners'}.",
    )):
        draw_text(screen, line, SMALL_FONT, DIM_COLOUR, (centre_x, rule_y + 38 + i * 20), "center")


def pick_cards():
    """(rectangle, kind, character name) of every card on the character page."""
    width, height = PICK_CARD
    for row, (kind, _) in enumerate(PICK_ROWS):
        for i, name in enumerate(theme.roster(theme.SIDE_OF[kind])):
            yield pygame.Rect(MENU_X + i * (width + PICK_GAP), PICK_Y + 28 + row * PICK_STEP, width, height), kind, name


def draw_picker(screen, mouse_pos=None, now=0):
    """The character page. The scene on the left shows the current choice."""
    screen.fill(PAPER)
    draw_menu_side(screen, now)

    def hovering(rect):
        return mouse_pos is not None and rect.collidepoint(mouse_pos)

    for row, (kind, heading) in enumerate(PICK_ROWS):
        chosen = theme.CHARACTERS[theme.PIECE_SPRITES[kind]]["name"]
        y = PICK_Y + row * PICK_STEP
        label = draw_text(screen, chosen, INFO_FONT, TEXT_COLOUR, (MENU_RIGHT, y + 7), "midright")
        draw_heading(screen, heading, MENU_X, y, label.left - 14)

    for rect, kind, name in pick_cards():
        chosen, hover = theme.PIECE_SPRITES[kind] == name, hovering(rect)
        fill = theme.SELECTED if chosen else (theme.SUN_SOFT if hover else theme.CARD)
        face = draw_card(screen, rect, fill, pressed=chosen)
        if chosen:
            draw_dashed_border(screen, face.inflate(-12, -12), rgb(theme.SELECTED_EDGE), phase=now // 70)
        lift = bounce(now, height=6, period=420) if hover and not chosen else 0
        ground = sprite_surface("shadow")
        ground.set_alpha(48)
        screen.blit(ground, ground.get_rect(center=(face.centerx, face.y + 67)))
        surface = sprite_surface(name, "happy" if chosen or hover else None)
        screen.blit(surface, surface.get_rect(center=(face.centerx, face.y + 46 - lift)))
        draw_text(screen, theme.CHARACTERS[name]["name"], SMALL_FONT, TEXT_COLOUR, (face.centerx, face.bottom - 21), "center")

    draw_button(screen, SURPRISE_BTN, "Surprise me", hovering(SURPRISE_BTN))
    draw_button(screen, DONE_BTN, "Done", hovering(DONE_BTN), primary=True)


def picker_click(position):
    """Handles a click on the character page. Returns True when the page is finished with."""
    if DONE_BTN.collidepoint(position):
        return True
    choice = None
    if SURPRISE_BTN.collidepoint(position):
        choice = theme.random_cast()
    for rect, kind, name in pick_cards():
        if rect.collidepoint(position):
            choice = {**theme.current_cast(), theme.SIDE_OF[kind]: name}
    if choice is not None:
        theme.use_cast(choice)
        if not theme.save_cast(choice):
            print(f"Could not save the characters to {theme.SETTINGS_FILE}")
    return False


def picker_loop(screen, clock):
    """Shows the character page until it is closed. Returns False if the window was closed."""
    while True:
        draw_picker(screen, pygame.mouse.get_pos(), pygame.time.get_ticks())
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_RETURN):
                return True
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and picker_click(event.pos):
                return True
        pygame.display.flip()
        clock.tick(30)


def menu_click(menu, position):
    """Handles a click on the rules or the opponent. Returns True if it was one."""
    rules = menu.trained_rules
    for name, rect in RULE_CARDS.items():
        if rect.collidepoint(position):
            menu.rule_set, menu.rank = name, 0
            theme.save_setting("rules", name)
            return True
    if RANK_LEFT_BTN.collidepoint(position) or RANK_RIGHT_BTN.collidepoint(position):
        menu.step(-1 if RANK_LEFT_BTN.collidepoint(position) else 1)
        return True
    if not menu.trained:
        if menu.version is not None and LOOK_BTN.collidepoint(position):
            menu.step_look_ahead()
            return True
        return False
    if KING_BTN.collidepoint(position):
        idx = KING_CAPTURE_MODES.index(rules['king_capture_mode'])
        rules['king_capture_mode'] = KING_CAPTURE_MODES[(idx + 1) % 3]
    elif EDGE_BTN.collidepoint(position):
        rules['edge_is_anvil'] = not rules['edge_is_anvil']
    elif CORNER_BTN.collidepoint(position):
        rules['corner_is_anvil'] = not rules['corner_is_anvil']
    else:
        return False
    return True


def role_selection_loop(screen, clock, menu, full_elo_state):
    """Shows the menu and keeps the choices in `menu`. Returns the human's role, or None on quit."""
    while True:
        draw_menu(screen, menu, full_elo_state, pygame.mouse.get_pos(), pygame.time.get_ticks())

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                menu.step(-1 if event.key == pygame.K_LEFT else 1)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if menu_click(menu, event.pos):
                    pass
                elif ATTACKER_BTN.collidepoint(event.pos):
                    return 0
                elif DEFENDER_BTN.collidepoint(event.pos):
                    return 1
                elif CHARACTERS_BTN.collidepoint(event.pos):
                    if not picker_loop(screen, clock):
                        return None
                    pygame.display.set_icon(piece_surface(KING, None, 2))

        pygame.display.flip()
        clock.tick(30)


def get_best_model_path(model_dir, role_name):
    """
    Finds the best (latest) model in the directory for the given role.
    role_name should be 'attacker' or 'defender'.
    """
    # 1. Check for the final fully trained model first
    final_model = os.path.join(model_dir, f"ppo_hnefatafl_{role_name}.zip")
    if os.path.exists(final_model):
        return final_model

    # 2. Look for checkpoints
    pattern = os.path.join(model_dir, f"ppo_{role_name}_iter_*.zip")
    checkpoints = glob.glob(pattern)

    if not checkpoints:
        raise FileNotFoundError(f"No {role_name} models found in {model_dir}")

    # Extract iteration numbers to find the latest
    best_iter = -1
    best_path = None

    for path in checkpoints:
        filename = os.path.basename(path)
        match = re.search(r'_iter_(\d+)', filename)
        if match:
            iteration = int(match.group(1))
            if iteration > best_iter:
                best_iter = iteration
                best_path = path

    if best_path is None:
        return sorted(checkpoints)[-1]

    return best_path


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Play Hnefatafl via Pygame GUI")
    parser.add_argument('--mcts_sims', type=int, default=50, help="Number of MCTS simulations per move (0 to disable)")
    parser.add_argument('--state_file', type=str, default="elo_state.json", help="Path to Elo state JSON")
    parser.add_argument('--rules', type=str, choices=list(RULE_CHOICES), default=None,
                        help="Rule set to start with (default: the last one used, or historical)")
    parser.add_argument('--config', type=str, default="config.yaml", help="Config file with the rules the checkpoints trained on")
    parser.add_argument('--log_file', type=str, default=DEFAULT_PATH,
                        help="Where the games are saved, for use as training data (one JSON object per line)")
    args = parser.parse_args()

    theme.use_cast(theme.load_cast())

    pygame.display.set_icon(piece_surface(KING, None, 2))
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Hnefatafl")
    clock = pygame.time.Clock()

    # The rules the checkpoints trained on
    trained_rules = {"king_capture_mode": "4_way", "edge_is_anvil": True, "corner_is_anvil": True}
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            c = yaml.safe_load(f) or {}
            trained_rules.update(c.get("rule_config") or {})
    menu = Menu(trained_rules, args.rules or theme.load_setting("rules"), self_play_versions(), theme.load_setting("opponent"), theme.load_setting("look_ahead"))

    # Load full Elo state
    full_elo_state = {}
    if os.path.exists(args.state_file):
        with open(args.state_file, "r") as f:
            full_elo_state = json.load(f)
            if len(full_elo_state) > 0 and "random_attacker" in full_elo_state:
                old_default = "king_4_way_edge_True_corner_True"
                full_elo_state = {old_default: full_elo_state}

    while True:
        human_role = role_selection_loop(screen, clock, menu, full_elo_state)
        if human_role is None:
            break

        rule_config = menu.rule_config
        env = HnefataflEnv(rule_config=rule_config)
        rule_id = rule_key(menu.rule_set, rule_config)

        # Setup Human Agent in state if not exists
        human_agent_name = "human_attacker" if human_role == 0 else "human_defender"
        if rule_id not in full_elo_state:
            full_elo_state[rule_id] = {}
        if human_agent_name not in full_elo_state[rule_id]:
            full_elo_state[rule_id][human_agent_name] = {"path": "human", "elo": 1000.0, "role": "attacker" if human_role == 0 else "defender", "games": 0}
        human_elo = full_elo_state[rule_id][human_agent_name]["elo"]

        # Determine Opponent
        opponent_role_name = "defender" if human_role == 0 else "attacker"
        opp_name, opp_path, opp_elo = menu.opponent(full_elo_state, opponent_role_name)
        print(f"Selected Opponent: {opp_name} (Elo: {opp_elo:.1f})")

        try:
            player = mcts = None   # `player`: the hand-written player or a self-play version
            if menu.version is not None:
                player = SelfPlayPlayer(menu.version, rule_config, menu.look_ahead)
            elif opp_path == HAND_WRITTEN:
                player = HandWrittenPlayer(rule_config)
            elif opp_path == "random":
                opponent_model = RandomAgent()  # without MCTS
            else:
                opponent_model = MaskablePPO.load(opp_path, device="cpu")
                mcts = build_search(opponent_model, human_role, full_elo_state, rule_config, args.mcts_sims)
        except Exception as e:
            print(f"Failed to load opponent model: {e}")
            break

        obs, info = env.reset()
        view = GameView(env.board, human_role, rule_config, agent_label(opp_name), opp_elo)
        random_opponent = opp_path == "random"
        if player is not None:
            opponent = {**player.record, "elo": opp_elo}
        else:
            opponent = {"kind": "random" if random_opponent else "checkpoint", "name": opp_name, "path": opp_path, "elo": opp_elo,
                        "search": {"kind": "mcts", "simulations": args.mcts_sims} if mcts is not None else None,
                        "deterministic": not random_opponent}
        log = GameLog(env, human_role, opponent, "desktop-gui", args.log_file)

        terminated = False
        truncated = False
        think_start_time = None
        think_delay = 0

        running_game = True
        while running_game:
            now = pygame.time.get_ticks()
            current_player = obs["current_player"]
            mask = env.unwrapped.valid_action_mask()
            game_over = terminated or truncated

            # Handle Events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    log.close()
                    pygame.quit()
                    return

                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running_game = False  # Back to the menu

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if game_over:
                        if view.result is not None and PLAY_AGAIN_BTN.collidepoint(event.pos):
                            running_game = False  # Break inner loop to restart
                        continue  # Ignore other clicks if game is over

                    square = square_at(event.pos)
                    if current_player == human_role and square is not None:
                        r, c = square
                        piece = env.board[r, c]
                        is_human_piece = (human_role == 0 and piece == ATTACKER) or (human_role == 1 and piece in (DEFENDER, KING))

                        if is_human_piece:
                            # Pick up a piece, or put it down again if it was already selected
                            if view.selected == (r, c):
                                view.selected, view.targets = None, []
                            else:
                                view.selected, view.targets = (r, c), legal_targets(mask, r, c)
                        elif view.selected is not None:
                            # Attempt to move the selected piece to this square
                            r1, c1 = view.selected
                            action = encode_action(r1, c1, r, c)
                            if mask[action] == 1 and human_role == 1 and view.warned != action and repeats(env, action):
                                # Legal, but it loses: say so once, and play it if the human insists
                                view.warned = action
                                view.toast, view.toast_until = "A 3rd repetition loses. Click again to play it", now + 3500
                            elif mask[action] == 1:
                                obs, reward, terminated, truncated, info = process_step(env, action, r1, c1, r, c, view, now)
                                log.step(action, "human", info, terminated, truncated)
                            else:
                                view.toast, view.toast_until = "That is not a legal move", now + 2000
                                view.selected, view.targets = None, []  # Deselect on invalid move

            # Work out the status line, and the result once the game has ended
            if terminated or truncated:
                if view.result is None:
                    if info.get("is_attacker_win"):
                        score = 1.0 if human_role == 0 else 0.0
                        title = "Attackers win"
                    elif info.get("is_defender_win"):
                        score = 1.0 if human_role == 1 else 0.0
                        title = "Defenders win"
                    else:
                        score = 0.5
                        title = "Draw"

                    new_human_elo, elo_change = record_result(
                        full_elo_state, rule_id, human_agent_name, human_elo, opp_name, opp_path, opp_elo,
                        opponent_role_name, score, args.state_file
                    )
                    outcome = {1.0: "You won", 0.0: "You lost", 0.5: "Nobody won"}[score]
                    colour = {1.0: WIN_COLOUR, 0.0: LOSS_COLOUR, 0.5: DRAW_COLOUR}[score]
                    view.result = {
                        "title": title,
                        "reason": REASONS.get(log.record["result"]["reason"]),
                        "detail": f"{outcome}.  Elo {new_human_elo:.1f} ({'+' if elo_change >= 0 else ''}{elo_change:.1f})",
                        "colour": colour,
                        "score": score,
                    }
                    view.status, view.status_colour = f"Game over: {title.lower()}", colour

            elif current_player == human_role:
                view.status, view.status_colour = "Your turn", WIN_COLOUR
                think_start_time = None  # Reset for next turn
                if mask[0] == 1 and mask.sum() == 1:
                    # No legal move: the mask only offers the placeholder action, which loses the game.
                    obs, reward, terminated, truncated, info = process_step(env, 0, 0, 0, 0, 0, view, now)
                    log.step(0, "human", info, terminated, truncated)

            else:
                view.status, view.status_colour = "Opponent thinking...", DIM_COLOUR
                if think_start_time is None:
                    think_start_time = now
                    think_delay = random.randint(500, 1500)

                if now - think_start_time > think_delay:
                    if player is not None:
                        action = player.move(env)
                    elif mcts is not None:
                        action = mcts.search(env, num_simulations=args.mcts_sims)
                    else:
                        action, _ = opponent_model.predict(obs, action_masks=mask, deterministic=True)
                    action = int(action)
                    r1 = action // (BOARD_SIZE**3)
                    c1 = (action % (BOARD_SIZE**3)) // (BOARD_SIZE**2)
                    r2 = (action % (BOARD_SIZE**2)) // BOARD_SIZE
                    c2 = action % BOARD_SIZE

                    # The search may take a while, so time the animation from when the move is made
                    obs, reward, terminated, truncated, info = process_step(env, action, r1, c1, r2, c2, view)
                    log.step(action, "ai", info, terminated, truncated, random_move=random_opponent)
                    think_start_time = None

            draw_frame(screen, view, pygame.mouse.get_pos(), pygame.time.get_ticks())
            pygame.display.flip()
            clock.tick(60)

        log.close()   # marks the game as abandoned if it was left before the end

    pygame.quit()


if __name__ == "__main__":
    main()
