"""
Hand-written knowledge about Hnefatafl positions, shared by the reward shaping in
train.py and the heuristic scripted player in scripted.py.

Two kinds of function live here:

* Threat finders. `winning_moves(env)` lists the moves that win on the spot for
  the player to move. It only looks at the moves that can possibly win (the king
  stepping onto a corner, or an attacker landing next to the king), so it is about
  a hundred times faster than trying every legal move, and gives the same answer.

* A potential function. `attacker_potential(board)` scores a position from the
  attacker's point of view, roughly in [-1, 1], from a few features a Hnefatafl
  player would look at first: material, how freely the king can move, how many
  routes to a corner it has, and how closely attackers surround it. The defender's
  potential is its negative.

The potential is used for potential-based reward shaping (Ng, Harada and Russell,
1999): each training step adds gamma * Phi(next) - Phi(now). Summed over a game
these terms telescope, so they cannot change which strategy is best; they only
tell the learner sooner whether a move helped.
"""
import numpy as np

EMPTY, ATTACKER, DEFENDER, KING = 0, 1, 2, 3
SIZE = 11
CORNERS = ((0, 0), (0, SIZE - 1), (SIZE - 1, 0), (SIZE - 1, SIZE - 1))
THRONE = (SIZE // 2, SIZE // 2)
RESTRICTED = set(CORNERS) | {THRONE}
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def encode(r1, c1, r2, c2):
    return r1 * SIZE**3 + c1 * SIZE**2 + r2 * SIZE + c2


def king_square(board):
    found = np.argwhere(board == KING)
    if len(found) == 0:
        return None
    return int(found[0][0]), int(found[0][1])


def king_destinations(board, king):
    """Every square the king at `king` can move to (it may pass and land on restricted squares)."""
    kr, kc = king
    out = []
    for dr, dc in DIRS:
        r, c = kr + dr, kc + dc
        while 0 <= r < SIZE and 0 <= c < SIZE and board[r, c] == EMPTY:
            out.append((r, c))
            r += dr
            c += dc
    return out


def corners_in_reach(board, square):
    """The corners a king standing on `square` could slide to in one move."""
    destinations = king_destinations(board, square)
    return [d for d in destinations if d in CORNERS]


def _king_escape_moves(env):
    king = king_square(env.board)
    if king is None:
        return []
    return [encode(*king, *corner) for corner in corners_in_reach(env.board, king)]


def _king_capture_candidates(env):
    """Attacker moves that land next to the king: the only moves that can capture it."""
    board = env.board
    king = king_square(board)
    if king is None:
        return []
    out = []
    for dr, dc in DIRS:
        ar, ac = king[0] + dr, king[1] + dc
        if not (0 <= ar < SIZE and 0 <= ac < SIZE) or board[ar, ac] != EMPTY or (ar, ac) in RESTRICTED:
            continue
        # Look outwards from the landing square for the first piece in each direction.
        for er, ec in DIRS:
            r, c = ar + er, ac + ec
            while 0 <= r < SIZE and 0 <= c < SIZE and board[r, c] == EMPTY:
                r += er
                c += ec
            if 0 <= r < SIZE and 0 <= c < SIZE and board[r, c] == ATTACKER:
                out.append(encode(r, c, ar, ac))
    return out


def winning_moves(env):
    """
    The legal moves that win immediately for the player to move, found by trying
    only the candidate moves (see the module docstring). Leaves `env` unchanged.
    """
    from scripted import try_move  # scripted imports this module, so import lazily

    if env.current_player == 1:
        candidates = _king_escape_moves(env)
    else:
        candidates = _king_capture_candidates(env)
    return sorted({a for a in candidates if try_move(env, a)[0]})


def attacker_potential(board):
    """
    How good `board` looks for the attacker, roughly in [-1, 1]. Features, each
    scaled to [0, 1]:
      material    captured defenders (out of 12) minus lost attackers (out of 24)
      king room   squares the king can move to, capped at 16
      escapes     squares the king can reach in one move from which a corner is
                  in a clear line (a two-move escape), capped at 4
      open corner a corner the king can reach in one move right now
      pressure    sides of the king held by an attacker, the board edge or an
                  empty restricted square
    A captured king scores 1 and a king on a corner -1, so the potential agrees
    with the game result at the end.
    """
    king = king_square(board)
    if king is None:
        return 1.0
    if king in CORNERS:
        return -1.0

    attackers = int((board == ATTACKER).sum())
    defenders = int((board == DEFENDER).sum())
    material = (12 - defenders) / 12.0 - (24 - attackers) / 24.0

    destinations = king_destinations(board, king)
    room = min(len(destinations), 16) / 16.0
    open_corner = 1.0 if any(d in CORNERS for d in destinations) else 0.0
    escape_squares = sum(1 for d in destinations if d not in CORNERS and corners_in_reach(board, d))
    escapes = min(escape_squares, 4) / 4.0

    pressure = 0
    for dr, dc in DIRS:
        r, c = king[0] + dr, king[1] + dc
        if not (0 <= r < SIZE and 0 <= c < SIZE):
            pressure += 1
        elif board[r, c] == ATTACKER or ((r, c) in RESTRICTED and board[r, c] == EMPTY):
            pressure += 1
    pressure /= 4.0

    value = 0.3 * material - 0.2 * room - 0.25 * escapes - 0.3 * open_corner + 0.25 * pressure
    return float(np.clip(value, -1.0, 1.0))


def potential_for(board, side):
    """The potential from the point of view of `side` (0 attacker, 1 defender)."""
    phi = attacker_potential(board)
    return phi if side == 0 else -phi
