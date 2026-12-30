"""
Renders one game between two checkpoints as a GIF.

    python visualiser.py --attacker path/to/ppo_attacker_iter_340 --defender path/to/ppo_defender_iter_340

The replay is drawn from the same colours, sprites and pixel font as the GUI
(all in theme.py), so it looks like the board you play on: the attackers are
garden bugs, the defenders are robot gardeners and the king is their sunflower.
"""
import argparse
import math

import numpy as np
import yaml
from PIL import Image
from sb3_contrib import MaskablePPO

import theme
from game import HnefataflEnv

# Layout of a frame, in screen pixels. Each drawn pixel of the board is PIXEL x PIXEL.
PIXEL = 2
SQUARE = theme.SQUARE_UNITS * PIXEL
FRAME = theme.FRAME_UNITS * PIXEL
MARGIN = 20
HEADER = 56
FOOTER = 58
SHADOW_OFFSET = 4

SLIDE_STEPS = 3      # in-between frames while a piece hops to its square
SLIDE_MS = 50
POP_MS = 140         # the frame in which captured pieces pop
HOLD_MS = 650        # how long each position is shown
INTRO_MS = 1800
FINAL_MS = 4000

ATTACKER, DEFENDER, KING = 1, 2, 3


def generate_animation(attacker_path, defender_path, output_filename="game_replay.gif", rule_config=None):
    """
    Plays one game between two checkpoints (greedy moves) and saves it as a GIF.
    `rule_config` must be the rule set the models were trained under; without it
    the environment falls back to its default rules.
    """
    print(f"Loading Attacker from: {attacker_path}")
    print(f"Loading Defender from: {defender_path}")

    try:
        attacker_model = MaskablePPO.load(attacker_path)
        defender_model = MaskablePPO.load(defender_path)
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Please ensure the paths point to the .zip files without the extension.")
        return

    env = HnefataflEnv(rule_config=rule_config)
    obs, info = env.reset()

    # Store history for the animation
    history = []

    # Record the initial state
    history.append({
        "board": env.board.copy(),
        "title": "Initial State",
        "turn": "Attacker"
    })

    terminated = False
    truncated = False
    step_count = 0
    max_steps = 200  # Safety limit

    print("Simulating game...")
    while not (terminated or truncated) and step_count < max_steps:
        current_player = obs["current_player"]
        mask = env.unwrapped.valid_action_mask()

        if current_player == 0:
            action, _ = attacker_model.predict(obs, action_masks=mask, deterministic=True)
            player_name = "Attacker"
        else:
            action, _ = defender_model.predict(obs, action_masks=mask, deterministic=True)
            player_name = "Defender"

        # Decode the flat action index into (start row, start col, end row, end col)
        action = int(action)
        r1 = action // (env.size**3)
        c1 = (action % (env.size**3)) // (env.size**2)
        r2 = (action % (env.size**2)) // env.size
        c2 = action % env.size

        move_str = f"{player_name} tried: ({r1},{c1}) to ({r2},{c2})"

        obs, reward, terminated, truncated, info = env.step(action)

        # Check why the game ended
        if info.get("error") == "invalid_move":
            title = f"Game Over: {player_name} made an INVALID move.\n{move_str}"
            outcome = "invalid"
        elif info.get("is_attacker_win") == 1.0:
            title = f"Game Over: Attacker WINS!\n{move_str}"
            outcome = "attacker"
        elif info.get("is_defender_win") == 1.0:
            title = f"Game Over: Defender WINS!\n{move_str}"
            outcome = "defender"
        else:
            title = f"Step {step_count + 1}: {move_str}"
            outcome = "draw" if (terminated or truncated) else None

        history.append({
            "board": env.board.copy(),
            "title": title,
            "turn": "Defender" if current_player == 0 else "Attacker",
            "player": player_name,
            "move": (r1, c1, r2, c2),
            "outcome": outcome,
        })

        step_count += 1

    print(f"Game finished in {step_count} steps. Generating GIF...")
    _render_gif(history, env.size, output_filename)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _square_corner(size, r, c):
    """Top-left pixel of square (r, c)."""
    return MARGIN + FRAME + c * SQUARE, HEADER + FRAME + r * SQUARE


def _square_centre(size, r, c):
    x, y = _square_corner(size, r, c)
    return x + SQUARE // 2, y + SQUARE // 2


def _text(canvas, text, colour, x, y, scale=2, anchor="left"):
    """Pixel-font text with the top of its capitals at y. Returns the x where it ends."""
    width = theme.text_width(text, scale)
    if anchor == "right":
        x -= width
    elif anchor == "centre":
        x -= width // 2
    theme.blit(canvas, theme.text_image(text, colour, scale), x, y)
    return x + width


def _dashed_border(canvas, x, y, side, colour, dash=4, width=2):
    for start in range(0, side, 2 * dash):
        length = min(dash, side - start)
        theme.fill(canvas, x + start, y, length, width, colour)
        theme.fill(canvas, x + start, y + side - width, length, width, colour)
        theme.fill(canvas, x, y + start, width, length, colour)
        theme.fill(canvas, x + side - width, y + start, width, length, colour)


def _piece(canvas, kind, centre, mood=None, lift=0, scale=PIXEL, shadow=True):
    x, y = int(centre[0]), int(centre[1])
    if shadow:
        ground = theme.sprite("shadow", None, scale)
        theme.blit(canvas, ground, x - ground.shape[1] // 2, y + 7 * scale - ground.shape[0] // 2, alpha=0.19)
    image = theme.piece_sprite(kind, mood, scale)
    theme.blit(canvas, image, x - image.shape[1] // 2, y - image.shape[0] // 2 - lift)


def _backdrop(size):
    """Everything that never changes: paper, title, the board with its shadow and coordinates."""
    board = theme.upscale(theme.board_image(), PIXEL)
    full = board.shape[0]
    canvas = np.zeros((HEADER + full + FOOTER, full + 2 * MARGIN, 4), dtype=np.uint8)
    theme.fill(canvas, 0, 0, canvas.shape[1], canvas.shape[0], theme.BACKGROUND)

    _text(canvas, "hnefatafl", theme.ACCENT, MARGIN, 18, scale=3)
    shadow = theme.upscale(theme.stepped_box(full // PIXEL, full // PIXEL, theme.CARD_SHADOW, theme.CARD_SHADOW, corner=3), PIXEL)
    theme.blit(canvas, shadow, MARGIN + SHADOW_OFFSET, HEADER + SHADOW_OFFSET)
    theme.blit(canvas, board, MARGIN, HEADER)

    # Row and column numbers, matching the (row, column) coordinates in the captions
    for i in range(size):
        along = FRAME + i * SQUARE + SQUARE // 2
        far = FRAME + size * SQUARE + FRAME // 2
        for cx, cy in ((along, FRAME // 2), (along, far), (FRAME // 2, along), (far, along)):
            _text(canvas, str(i), theme.LAWN_ALT, MARGIN + cx, HEADER + cy - 3, scale=1, anchor="centre")
    return canvas


def _draw_position(backdrop, size, board, last_move=None, moods=None, skip=None):
    """The backdrop with the last-move highlight and the pieces of `board`, except the square `skip`."""
    canvas = backdrop.copy()
    if last_move is not None:
        r1, c1, r2, c2 = last_move
        theme.fill(canvas, *_square_corner(size, r1, c1), SQUARE, SQUARE, theme.LAST_MOVE, alpha=120)
        theme.fill(canvas, *_square_corner(size, r2, c2), SQUARE, SQUARE, theme.LAST_MOVE, alpha=215)
        _dashed_border(canvas, *_square_corner(size, r2, c2), SQUARE, theme.LAST_MOVE_EDGE)
    for r in range(size):
        for c in range(size):
            if board[r, c] != 0 and (r, c) != skip:
                _piece(canvas, int(board[r, c]), _square_centre(size, r, c), (moods or {}).get((r, c)))
    return canvas


def _draw_footer(canvas, size, caption, colour, icons, ply, plies, lost):
    """Ply counter at the top right; under the board the caption and the pieces captured so far."""
    right = canvas.shape[1] - MARGIN
    _text(canvas, f"ply {ply}/{plies}", theme.TEXT_DIM, right, 24, anchor="right")

    y = HEADER + 2 * FRAME + size * SQUARE + SHADOW_OFFSET + 12
    x = MARGIN
    for kind, mood in icons:
        _piece(canvas, kind, (x + 16, y + 16), mood, shadow=False)
        x += 36
    _text(canvas, caption, colour, x + (6 if icons else 0), y + 9)

    # Pieces captured so far, right-aligned: a count beside a small dizzy piece
    x = right
    for kind in (DEFENDER, ATTACKER):
        if lost[kind]:
            x -= 32
            _piece(canvas, kind, (x + 16, y + 16), "dizzy", shadow=False)
            x -= theme.text_width(str(lost[kind]), 2) + 4
            _text(canvas, str(lost[kind]), theme.TEXT_DIM, x, y + 9)
            x -= 14


def _burst(canvas, centre, reach, size):
    """Petals and leaves flying out from a captured piece."""
    for i in range(8):
        angle = i * math.pi / 4 + 0.4
        x = int(centre[0] + math.cos(angle) * reach) // PIXEL * PIXEL
        y = int(centre[1] + math.sin(angle) * reach) // PIXEL * PIXEL
        theme.fill(canvas, x - size // 2, y - size // 2, size, size, theme.PETAL if i % 2 == 0 else theme.LEAF)


def _captions(state, ply):
    """(caption, colour, icons, moods of the winning pieces) for the position after `ply` plies."""
    if ply == 0:
        return "bugs attack, robots guard the king", theme.TEXT_DIM, [], None
    side = state.get("player", state.get("turn", "")).lower()
    icons = [(ATTACKER, None)] if side == "attacker" else [(DEFENDER, None)]
    move = state.get("move")
    where = f"({move[0]},{move[1]}) to ({move[2]},{move[3]})" if move else ""
    outcome = state.get("outcome")
    if outcome == "attacker":
        return f"attackers win in {ply} plies", theme.LOSS, [(ATTACKER, "happy")], (ATTACKER,)
    if outcome == "defender":
        return f"defenders win in {ply} plies", theme.WIN, [(DEFENDER, "happy"), (KING, "happy")], (DEFENDER, KING)
    if outcome == "invalid":
        return f"{side} has no legal move", theme.LOSS, icons, None
    if outcome == "draw":
        return f"draw after {ply} plies", theme.TEXT_DIM, [], None
    return f"{side} {where}", theme.TEXT, icons, None


class _Frames:
    """
    Collects the frames as palette images. Every frame shares one palette, built
    up as new colours appear, which keeps the colours exact, the memory use at
    one byte per pixel and the file small (only what changes is stored).
    """

    def __init__(self):
        self.images, self.durations, self.index_of = [], [], {}

    def _index(self, packed):
        if packed not in self.index_of:
            if len(self.index_of) < 256:
                self.index_of[packed] = len(self.index_of)
            else:  # palette full (never happens with the theme's colours): use the nearest colour
                rgb = [(packed >> 16) & 255, (packed >> 8) & 255, packed & 255]
                nearest = min(self.index_of, key=lambda other: sum(
                    (((other >> shift) & 255) - channel) ** 2 for shift, channel in zip((16, 8, 0), rgb)))
                return self.index_of[nearest]
        return self.index_of[packed]

    def add(self, canvas, duration):
        packed = (canvas[..., 0].astype(np.uint32) << 16) | (canvas[..., 1].astype(np.uint32) << 8) | canvas[..., 2]
        values, inverse = np.unique(packed, return_inverse=True)
        lookup = np.array([self._index(int(value)) for value in values], dtype=np.uint8)
        self.images.append(Image.fromarray(lookup[inverse].reshape(packed.shape), "P"))
        self.durations.append(duration)

    def save(self, filename):
        palette = [0] * (3 * len(self.index_of))
        for packed, index in self.index_of.items():
            palette[3 * index:3 * index + 3] = [(packed >> 16) & 255, (packed >> 8) & 255, packed & 255]
        for image in self.images:
            image.putpalette(palette)
        self.images[0].save(filename, save_all=True, append_images=self.images[1:], duration=self.durations, loop=0)


def _render_gif(history, size, output_filename):
    """Draws every position of `history`, with the moves animated, and saves them as a GIF."""
    backdrop = _backdrop(size)
    plies = len(history) - 1
    slide_steps = SLIDE_STEPS if plies <= 80 else 1   # long games get fewer in-between frames
    frames = _Frames()
    lost = {ATTACKER: 0, DEFENDER: 0, KING: 0}

    def add(canvas, caption, colour, icons, ply, duration):
        _draw_footer(canvas, size, caption, colour, icons, ply, plies, lost)
        frames.add(canvas, duration)

    caption, colour, icons, _ = _captions(history[0], 0)
    add(_draw_position(backdrop, size, history[0]["board"]), caption, colour, icons, 0, INTRO_MS)

    for ply in range(1, len(history)):
        state, before, after = history[ply], history[ply - 1]["board"], history[ply]["board"]
        caption, colour, icons, winners = _captions(state, ply)
        move = state.get("move")
        last = ply == len(history) - 1
        moved = move is not None and state.get("outcome") != "invalid" and before[move[0], move[1]] != 0

        if moved:
            r1, c1, r2, c2 = move
            kind = int(before[r1, c1])
            # Pieces that were on the board before the move and are gone after it
            captured = [(r, c, int(before[r, c])) for r in range(size) for c in range(size)
                        if before[r, c] != 0 and after[r, c] == 0 and (r, c) != (r1, c1)]
            mover_caught = after[r2, c2] == 0

            # The piece hops to its square
            (x1, y1), (x2, y2) = _square_centre(size, r1, c1), _square_centre(size, r2, c2)
            for step in range(1, slide_steps + 1):
                progress = step / (slide_steps + 1)
                canvas = _draw_position(backdrop, size, before, history[ply - 1].get("move"), skip=(r1, c1))
                eased = 1 - (1 - progress) ** 2
                hop = int(math.sin(math.pi * progress) * 8) // PIXEL * PIXEL
                _piece(canvas, kind, (x1 + (x2 - x1) * eased, y1 + (y2 - y1) * eased), lift=hop)
                add(canvas, caption, colour, icons, ply, SLIDE_MS)

            # Anything captured pops
            if captured or mover_caught:
                canvas = _draw_position(backdrop, size, after, move)
                if mover_caught:
                    captured.append((r2, c2, kind))
                for r, c, piece in captured:
                    centre = _square_centre(size, r, c)
                    _piece(canvas, piece, centre, "dizzy", shadow=False)
                    _burst(canvas, centre, 26, 6)
                    lost[piece] += 1
                add(canvas, caption, colour, icons, ply, POP_MS)

        moods = None
        if winners:
            moods = {(r, c): "happy" for r in range(size) for c in range(size) if after[r, c] in winners}
        canvas = _draw_position(backdrop, size, after, move if moved else None, moods)
        add(canvas, caption, colour, icons, ply, FINAL_MS if last else HOLD_MS)

    try:
        frames.save(output_filename)
        print(f"Successfully saved animation to {output_filename}")
    except Exception as e:
        print(f"Failed to save GIF: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualise Hnefatafl RL Agents")
    parser.add_argument('--attacker', type=str, required=True, help='Path to attacker model (without .zip)')
    parser.add_argument('--defender', type=str, required=True, help='Path to defender model (without .zip)')
    parser.add_argument('--out', type=str, default='game_replay.gif', help='Output GIF filename')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file to read rule_config from')

    args = parser.parse_args()

    with open(args.config, 'r') as f:
        rule_config = (yaml.safe_load(f) or {}).get("rule_config", {})

    generate_animation(args.attacker, args.defender, args.out, rule_config=rule_config)
