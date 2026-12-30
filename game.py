import numpy as np
import gymnasium as gym
from gymnasium import spaces

class HnefataflEnv(gym.Env):
    """
    A custom Gymnasium environment for the board game Hnefatafl.
    
    Observation Space:
        - A dictionary containing:
            - "board": an 11x11 grid where 0=Empty, 1=Attacker, 2=Defender, 3=King.
            - "current_player": 0 for Attacker's turn, 1 for Defender's turn.
            
    Action Space:
        - Discrete(11**4 = 14641). An action encodes a move from (r1, c1) to (r2, c2)
          as r1 * 11**3 + c1 * 11**2 + r2 * 11 + c2. Use valid_action_mask() to get
          the legal moves for the player to move.

    Rewards (for the player who made the move):
        - +10 for a winning move, -10 for a move that loses the game.
        - -10 for an invalid move (which also terminates the episode).
        - -0.01 per step to encourage the agent to win quickly.
        - Shaping terms, selected by rule_config["reward_mode"]: "legacy" (material
          and king distance), "attacker_v2" (see step()) or "sparse" (none).

    The rules are a Hnefatafl variant, not Copenhagen Hnefatafl: see README.md.
    """
    
    metadata = {"render_modes": ["ansi", "human"]}

    # Piece Definitions
    EMPTY = 0
    ATTACKER = 1
    DEFENDER = 2
    KING = 3

    def __init__(self, render_mode=None, rule_config=None):
        super().__init__()
        self.size = 11
        self.restricted = [(0, 0), (0, self.size-1), (self.size-1, 0), (self.size-1, self.size-1), (5, 5)]
        
        # Rule Configurations
        self.rule_config = rule_config or {}
        self.king_capture_mode = self.rule_config.get("king_capture_mode", "4_way") # "4_way", "2_way_always", "2_way_outside_throne"
        self.edge_is_anvil = self.rule_config.get("edge_is_anvil", True)
        self.corner_is_anvil = self.rule_config.get("corner_is_anvil", True)
        # Options used by the phone game (phone/engine.js). The defaults keep the rules
        # of the original training runs. edge_is_anvil may also be "king": the edge then
        # counts against the king but does not capture other pieces.
        self.edge_hits_king = bool(self.edge_is_anvil)
        self.edge_is_anvil = self.edge_is_anvil is True
        self.throne_is_passable = self.rule_config.get("throne_is_passable", True)
        self.king_is_armed = self.rule_config.get("king_is_armed", False)
        self.sandwich_is_fatal = self.rule_config.get("sandwich_is_fatal", True)
        self.beside_throne_all_sides = self.rule_config.get("king_beside_throne_needs_all_sides", False)
        # Rules of historical and tournament tafl; see rules.py for complete sets.
        self.escape_at_edge = self.rule_config.get("escape", "corner") == "edge"
        if self.escape_at_edge:
            self.restricted = [(5, 5)]  # the corners are ordinary squares
        self.encirclement_wins = self.rule_config.get("encirclement_wins", False)
        self.shieldwall = self.rule_config.get("shieldwall", False)
        self.edge_fort_wins = self.rule_config.get("edge_fort_wins", False)
        self.repetition = self.rule_config.get("repetition", "allowed")  # or "defender_loses"
        self.guard_falls = self.rule_config.get("guard_falls_beside_king", False)
        self.positions_seen = {}

        # Reward shaping mode: "legacy" (original) or "attacker_v2".
        # attacker_v2 = shaping toward king capture built from a potential function
        # (gives the attacker the win-condition gradient the legacy reward lacked)
        # + timeout counts as an attacker loss (removes the "stall to a draw" escape
        # hatch). See step() for what this shaping does and does not guarantee.
        self.reward_mode = self.rule_config.get("reward_mode", "legacy")
        self.shaping_weight = self.rule_config.get("shaping_weight", 3.0)
        self.shaping_gamma = self.rule_config.get("shaping_gamma", 0.99)
        
        # 1. FLATTENED ACTION SPACE: 11^4 = 14641 possible moves
        self.action_space = spaces.Discrete(self.size**4)
        
        self.observation_space = spaces.Dict({
            "board": spaces.Box(low=0, high=3, shape=(self.size, self.size), dtype=np.int8),
            "current_player": spaces.Discrete(2)
        })
        self.render_mode = render_mode
        self.max_steps = 500
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialise empty board
        self.board = np.zeros((self.size, self.size), dtype=np.int8)
        
        # Place King in the centre
        self.board[5, 5] = self.KING
        
        # Place Defenders
        defenders = [
            (3,5), (4,5), (6,5), (7,5), 
            (5,3), (5,4), (5,6), (5,7), 
            (4,4), (4,6), (6,4), (6,6)
        ]
        for r, c in defenders:
            self.board[r, c] = self.DEFENDER
            
        # Place Attackers
        attackers = [
            (0,3), (0,4), (0,5), (0,6), (0,7), (1,5),
            (10,3), (10,4), (10,5), (10,6), (10,7), (9,5),
            (3,0), (4,0), (5,0), (6,0), (7,0), (5,1),
            (3,10), (4,10), (5,10), (6,10), (7,10), (5,9)
        ]
        for r, c in attackers:
            self.board[r, c] = self.ATTACKER
            
        # 0 = Attackers, 1 = Defenders
        self.current_player = 0 
        self.current_step = 0
        self.positions_seen = {(self.board.tobytes(), 0): 1}
        
        return self._get_obs(), self._get_info()

    def step(self, action):
        r1 = action // (self.size**3)
        c1 = (action % (self.size**3)) // (self.size**2)
        r2 = (action % (self.size**2)) // self.size
        c2 = action % self.size
        
        self.current_step += 1
        
        # Validate move
        if not self._is_valid_move(r1, c1, r2, c2):
            # Penalise heavily for invalid moves and end the episode
            info = self._get_info()
            info["error"] = "invalid_move"
            # The opponent wins if the current player makes an invalid move
            if self.current_player == 0:
                info["is_defender_win"] = 1.0
            else:
                info["is_attacker_win"] = 1.0
            return self._get_obs(), -10.0, True, False, info
            
        # Pre-move piece and King tracking
        attackers_before = np.sum(self.board == self.ATTACKER)
        defenders_before = np.sum(self.board == self.DEFENDER)
        
        king_pos = np.argwhere(self.board == self.KING)
        king_dist_before = 0
        corners = [(0, 0), (0, self.size-1), (self.size-1, 0), (self.size-1, self.size-1)]
        if len(king_pos) > 0:
            kr, kc = king_pos[0]
            king_dist_before = min(abs(kr - r) + abs(kc - c) for r, c in corners)

        # Potential (attacker's perspective) before the move, for potential-based shaping
        phi_before = self._attacker_potential() if self.reward_mode == "attacker_v2" else 0.0

        # Execute move
        piece = self.board[r1, c1]
        self.board[r2, c2] = piece
        self.board[r1, c1] = self.EMPTY
        
        # Process any captures resulting from this move
        self._check_captures(r2, c2)

        # Potential (attacker's perspective) after the move + captures
        phi_after = self._attacker_potential() if self.reward_mode == "attacker_v2" else 0.0

        # Post-move piece and King tracking
        attackers_after = np.sum(self.board == self.ATTACKER)
        defenders_after = np.sum(self.board == self.DEFENDER)
        
        king_pos = np.argwhere(self.board == self.KING)
        king_dist_after = king_dist_before
        if len(king_pos) > 0:
            kr, kc = king_pos[0]
            king_dist_after = min(abs(kr - r) + abs(kc - c) for r, c in corners)
            
        attackers_lost = attackers_before - attackers_after
        defenders_lost = defenders_before - defenders_after
        
        # Check win conditions
        winner = self._check_win()
        if winner is None:
            winner = self._check_ring_and_fort()
        if winner is None and self.repetition == "defender_loses":
            # A position that comes up for the third time: the defenders must avoid it.
            key = (self.board.tobytes(), 1 - self.current_player)
            self.positions_seen[key] = self.positions_seen.get(key, 0) + 1
            if self.positions_seen[key] >= 3:
                winner = self.ATTACKER
        terminated = False
        truncated = False
        reward = -0.01  # Small step penalty
        
        # Apply Reward Shaping
        shaping_reward = 0.0
        if self.reward_mode == "attacker_v2":
            # Shaping toward the ATTACKER's win condition (king capture), computed per
            # ply as F = gamma * Phi(s') - Phi(s), where s' is the board right after
            # this move. The mover gets F if it is the attacker and -F if it is the
            # defender, so the two sides' shaping terms mirror each other.
            #
            # This is NOT guaranteed to be policy-invariant. The potential-based
            # shaping result (Ng et al., 1999) needs s and s' to be consecutive states
            # of the learning agent. In training, each agent's transition spans its
            # own move AND the opponent's reply (see OpponentWrapper in train.py), but
            # it is only paid the shaping term for its own half, so the terms do not
            # telescope over an episode. Treat this as ordinary reward shaping that
            # can change which policies are optimal.
            F_att = self.shaping_weight * (self.shaping_gamma * phi_after - phi_before)
            shaping_reward = F_att if self.current_player == 0 else -F_att
        elif self.reward_mode == "sparse":
            # No shaping in the environment: only the result and the step penalty.
            # train.py can add potential-based shaping instead (reward_shaping).
            pass
        else:
            # Legacy material / king-distance shaping
            if self.current_player == 0: # Attacker
                shaping_reward += (defenders_lost * 0.2)
                shaping_reward -= (attackers_lost * 0.2)
                if king_dist_after < king_dist_before:
                    shaping_reward -= 0.1
            else: # Defender
                shaping_reward += (attackers_lost * 0.2)
                shaping_reward -= (defenders_lost * 0.2)
                if king_dist_after < king_dist_before:
                    shaping_reward += 0.1

        reward += shaping_reward
        
        info = self._get_info()
        
        if winner == self.ATTACKER:
            terminated = True
            reward = 10.0 if self.current_player == 0 else -10.0
            info["is_attacker_win"] = 1.0
        elif winner == self.DEFENDER:
            terminated = True
            reward = 10.0 if self.current_player == 1 else -10.0
            info["is_defender_win"] = 1.0
        elif self.current_step >= self.max_steps:
            if self.reward_mode == "attacker_v2":
                # Timeout = attacker failed to capture the king in time -> defender wins.
                # Removes the "stall to a draw" escape hatch for the weaker attacker.
                terminated = True
                reward = 10.0 if self.current_player == 1 else -10.0
                info["is_defender_win"] = 1.0
            else:
                truncated = True
                info["is_draw"] = 1.0
            
        # Swap turns if game continues
        if not (terminated or truncated):
            self.current_player = 1 - self.current_player
            
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        char_map = {self.EMPTY: '.', self.ATTACKER: 'X', self.DEFENDER: 'O', self.KING: 'K'}
        output = []
        
        header = "   " + " ".join([str(i).zfill(2) for i in range(self.size)])
        output.append(header)
        
        for r in range(self.size):
            row_str = f"{r:02d} "
            for c in range(self.size):
                if self.board[r, c] == self.EMPTY and (r, c) in self.restricted:
                    row_str += " + "
                else:
                    row_str += f" {char_map[self.board[r, c]]} "
            output.append(row_str)
            
        output_str = "\n".join(output) + "\n"
        
        if self.render_mode == "human":
            print(output_str)
            
        return output_str

    def _get_obs(self):
        return {
            "board": self.board.copy(),
            "current_player": self.current_player
        }
        
    def _get_info(self):
        attackers_rem = np.sum(self.board == self.ATTACKER)
        defenders_rem = np.sum(self.board == self.DEFENDER)
        
        return {
            "current_player_str": "Attacker" if self.current_player == 0 else "Defender",
            "is_attacker_win": 0.0,
            "is_defender_win": 0.0,
            "is_draw": 0.0,
            "attacker_pieces_lost_pct": 1.0 - (attackers_rem / 24.0),
            "defender_pieces_lost_pct": 1.0 - (defenders_rem / 12.0)
        }

    def _attacker_potential(self):
        """
        Position quality from the ATTACKER's perspective, in roughly [0, 1]
        (higher = better for the attacker). Used for potential-based reward shaping
        so the attacker gets a dense gradient toward its win condition (capturing the
        king) -- something the legacy reward never provided. Components:
          - king encirclement: fraction of the king's 4 orthogonal sides that are an
            attacker, the board edge, or a restricted (hostile) square,
          - king distance from the nearest corner (the attacker wants it far),
          - defender material captured.
        """
        king_pos = np.argwhere(self.board == self.KING)
        if len(king_pos) == 0:
            return 1.0  # King already captured: best possible for the attacker

        kr, kc = king_pos[0]

        enc = 0
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = kr + dr, kc + dc
            if nr < 0 or nr >= self.size or nc < 0 or nc >= self.size:
                enc += 1  # board edge encloses the king
            elif self.board[nr, nc] == self.ATTACKER:
                enc += 1
            elif (nr, nc) in self.restricted:
                enc += 1  # empty throne / corner are hostile to the king
        enc_frac = enc / 4.0

        corners = [(0, 0), (0, self.size-1), (self.size-1, 0), (self.size-1, self.size-1)]
        king_dist = min(abs(kr - r) + abs(kc - c) for r, c in corners)
        # Max distance to the nearest corner occurs at the centre (= self.size - 1)
        dist_frac = king_dist / float(self.size - 1)

        defenders_rem = np.sum(self.board == self.DEFENDER)
        material_frac = 1.0 - (defenders_rem / 12.0)

        return 0.5 * enc_frac + 0.3 * dist_frac + 0.2 * material_frac

    def _is_valid_move(self, r1, c1, r2, c2):
        piece = self.board[r1, c1]
        
        # Square is empty
        if piece == self.EMPTY:
            return False
            
        # Wrong player's piece
        if self.current_player == 0 and piece != self.ATTACKER:
            return False
        if self.current_player == 1 and piece not in (self.DEFENDER, self.KING):
            return False
            
        # Destination occupied
        if self.board[r2, c2] != self.EMPTY:
            return False
            
        # Restricted squares
        if (r2, c2) in self.restricted and piece != self.KING:
            return False
            
        # Must move in a straight line orthogonally
        if r1 != r2 and c1 != c2:
            return False
            
        # Check path for obstructions
        if r1 == r2:
            step = 1 if c2 > c1 else -1
            for c in range(c1 + step, c2, step):
                if self.board[r1, c] != self.EMPTY or self._throne_blocks(r1, c, piece):
                    return False
        else:
            step = 1 if r2 > r1 else -1
            for r in range(r1 + step, r2, step):
                if self.board[r, c1] != self.EMPTY or self._throne_blocks(r, c1, piece):
                    return False
                    
        return True
    
    def _throne_blocks(self, r, c, piece):
        return (r, c) == (5, 5) and piece != self.KING and not self.throne_is_passable

    def valid_action_mask(self):
        """
        Generates a 1D boolean array of length 14641.
        True (1) means the action is valid, False (0) means invalid.
        """
        mask = np.zeros(self.size**4, dtype=np.int8)
        
        # Determine valid pieces for the current player
        valid_pieces = [self.ATTACKER] if self.current_player == 0 else [self.DEFENDER, self.KING]
        
        # Optimised raycasting: search outwards from each valid piece
        for r1 in range(self.size):
            for c1 in range(self.size):
                if self.board[r1, c1] in valid_pieces:
                    piece = self.board[r1, c1]
                    
                    # Raycast in 4 directions: Up, Down, Left, Right
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        r2, c2 = r1 + dr, c1 + dc
                        
                        while 0 <= r2 < self.size and 0 <= c2 < self.size:
                            # Stop raycast if blocked by another piece
                            if self.board[r2, c2] != self.EMPTY or self._throne_blocks(r2, c2, piece):
                                break
                            
                            # Check destination restriction
                            is_restricted = (r2, c2) in self.restricted
                            
                            # Standard pieces can pass through the centre, but cannot land on restricted squares
                            if not (is_restricted and piece != self.KING):
                                # Encode action to 1D index
                                action_idx = (r1 * 1331) + (c1 * 121) + (r2 * 11) + c2
                                mask[action_idx] = 1
                                
                            # Continue raycasting further in this direction
                            r2 += dr
                            c2 += dc
                            
        # Edge Case: If a player is completely boxed in and has no legal moves.
        # Unmask index 0 to force a handled invalid move and end the episode gracefully.
        if not mask.any():
            mask[0] = 1
            
        return mask

    def _check_captures(self, r, c):
        enemy = [self.ATTACKER] if self.current_player == 1 else [self.DEFENDER, self.KING]
        friendly = [self.DEFENDER] if self.current_player == 1 else [self.ATTACKER]
        
        def is_hostile(check_r, check_c, for_king=False):
            # Edge of board acts as a hostile anvil
            if check_r < 0 or check_r >= self.size or check_c < 0 or check_c >= self.size:
                return self.edge_hits_king if for_king else self.edge_is_anvil
            # Enemy pieces are hostile
            if for_king:
                if self.board[check_r, check_c] == self.ATTACKER:
                    return True
            else:
                if self.board[check_r, check_c] in enemy:
                    return True
            # Empty restricted squares are hostile
            if (check_r, check_c) in self.restricted and self.board[check_r, check_c] == self.EMPTY:
                if (check_r, check_c) != (5, 5) and not self.corner_is_anvil:
                    return False
                return True
            return False

        moved_piece = self.board[r, c]
        
        # --- Check for Suicide ---
        if moved_piece == self.KING:
            # King suicide (moving into a 4-way surround)
            is_suicided = self.sandwich_is_fatal
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                if not is_hostile(r + dr, c + dc, for_king=True):
                    is_suicided = False
                    break
            if is_suicided:
                self.board[r, c] = self.EMPTY
                return
            
            # Weaponless King: unless it is armed, the King cannot initiate captures
            if not self.king_is_armed:
                return
            
        elif self.sandwich_is_fatal:
            # Standard piece suicide (moving into a 2-way sandwich)
            left_hostile = is_hostile(r, c - 1)
            right_hostile = is_hostile(r, c + 1)
            up_hostile = is_hostile(r - 1, c)
            down_hostile = is_hostile(r + 1, c)
            
            if (left_hostile and right_hostile) or (up_hostile and down_hostile):
                self.board[r, c] = self.EMPTY
                return

        # --- Check for Captures Initiated by the Moved Piece ---
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for dr, dc in directions:
            adj_r, adj_c = r + dr, c + dc
            far_r, far_c = r + 2*dr, c + 2*dc
            
            if 0 <= adj_r < self.size and 0 <= adj_c < self.size:
                target_piece = self.board[adj_r, adj_c]
                if target_piece in enemy:
                    if target_piece == self.KING:
                        needs_4_way = False
                        if self.king_capture_mode == "4_way":
                            needs_4_way = True
                        elif self.king_capture_mode == "2_way_outside_throne":
                            # Needs 4-way if on the throne
                            if (adj_r, adj_c) == (5, 5):
                                needs_4_way = True
                        if self.beside_throne_all_sides and abs(adj_r - 5) + abs(adj_c - 5) == 1:
                            needs_4_way = True
                        
                        if needs_4_way:
                            # King requires 4-way surround to be captured
                            is_captured = True
                            for k_dr, k_dc in directions:
                                if not is_hostile(adj_r + k_dr, adj_c + k_dc, for_king=True):
                                    is_captured = False
                                    break
                            if is_captured:
                                self.board[adj_r, adj_c] = self.EMPTY
                        else:
                            # King is captured like a normal piece
                            far_is_hostile = False
                            if far_r < 0 or far_r >= self.size or far_c < 0 or far_c >= self.size:
                                far_is_hostile = self.edge_hits_king
                            else:
                                if self.board[far_r, far_c] in friendly:
                                    far_is_hostile = True
                                elif (far_r, far_c) in self.restricted and self.board[far_r, far_c] == self.EMPTY:
                                    if (far_r, far_c) != (5, 5) and not self.corner_is_anvil:
                                        far_is_hostile = False
                                    else:
                                        far_is_hostile = True
                                        
                            if far_is_hostile:
                                self.board[adj_r, adj_c] = self.EMPTY
                    else:
                        # Standard capture logic: check the "far" side of the sandwich
                        far_is_hostile = False
                        if far_r < 0 or far_r >= self.size or far_c < 0 or far_c >= self.size:
                            far_is_hostile = self.edge_is_anvil
                        else:
                            if self.board[far_r, far_c] in friendly:
                                far_is_hostile = True
                            elif self.board[far_r, far_c] == self.KING and self.king_is_armed and self.current_player == 1:
                                far_is_hostile = True
                            elif self.guard_falls and self.current_player == 0 and (far_r, far_c) == (5, 5) and self.board[5, 5] == self.KING:
                                # The king is held on his throne and this is his last guard (Linnaeus, rule 10)
                                far_is_hostile = sum(self.board[s] == self.ATTACKER for s in self._neighbours((5, 5))) == 3
                            elif (far_r, far_c) in self.restricted and self.board[far_r, far_c] == self.EMPTY:
                                if (far_r, far_c) != (5, 5) and not self.corner_is_anvil:
                                    far_is_hostile = False
                                else:
                                    far_is_hostile = True
                                
                        if far_is_hostile:
                            self.board[adj_r, adj_c] = self.EMPTY

        if self.shieldwall:
            self._capture_shieldwall(r, c)

    def _on_edge(self, square):
        return min(square) == 0 or max(square) == self.size - 1

    def _neighbours(self, square):
        r, c = square
        return [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < self.size and 0 <= c + dc < self.size]

    def _area(self, start, allowed):
        """The squares that can be walked to from `start` through squares where allowed(square) holds."""
        area, frontier = set(start), list(start)
        while frontier:
            for square in self._neighbours(frontier.pop()):
                if square not in area and allowed(square):
                    area.add(square)
                    frontier.append(square)
        return area

    def _edge_rows(self):
        """The four sides, each as (squares in order, the step that leads inwards)."""
        last = self.size - 1
        return [([(0, i) for i in range(self.size)], (1, 0)), ([(last, i) for i in range(self.size)], (-1, 0)),
                ([(i, 0) for i in range(self.size)], (0, 1)), ([(i, last) for i in range(self.size)], (0, -1))]

    def _capture_shieldwall(self, r, c):
        """A row of two or more on the edge, bracketed by this move and faced along its length, is captured (not a king)."""
        attacking = self.current_player == 0
        mine = {self.ATTACKER} if attacking else {self.DEFENDER} | ({self.KING} if self.king_is_armed else set())
        theirs = {self.DEFENDER, self.KING} if attacking else {self.ATTACKER}
        for squares, inwards in self._edge_rows():
            if (r, c) not in squares:
                continue
            here = squares.index((r, c))
            for way in (1, -1):
                row, k = [], here + way
                while 0 <= k < self.size and self.board[squares[k]] in theirs:
                    row.append(squares[k])
                    k += way
                if len(row) < 2 or not 0 <= k < self.size:
                    continue
                corner = squares[k] in self.restricted and self.board[squares[k]] == self.EMPTY and self.corner_is_anvil
                faced = all(self.board[a + inwards[0], b + inwards[1]] in mine for a, b in row)
                if faced and (corner or self.board[squares[k]] in mine):
                    for square in row:
                        if self.board[square] != self.KING:
                            self.board[square] = self.EMPTY

    def _check_ring_and_fort(self):
        """The wins that need no contact with the king: a closed ring, or an unbreakable fort on the edge."""
        squares = [(r, c) for r in range(self.size) for c in range(self.size)]
        if self.encirclement_wins and self.current_player == 0:
            outside = self._area([s for s in squares if self._on_edge(s) and self.board[s] != self.ATTACKER],
                                 lambda s: self.board[s] != self.ATTACKER)
            if not any(self.board[s] in (self.DEFENDER, self.KING) for s in outside):
                return self.ATTACKER
        if self.edge_fort_wins and self.current_player == 1 and not self.escape_at_edge:
            king = tuple(int(x) for x in np.argwhere(self.board == self.KING)[0])
            if self._on_edge(king) and self._fort_holds(king, squares):
                return self.DEFENDER
        return None

    def _fort_holds(self, king, squares):
        """
        Could attackers standing on every square outside ever break in? Take away the
        defenders they could capture until none is left to take, and see if they are in.
        """
        corners = [s for s in self.restricted if s != (5, 5)]
        walls = {s for s in squares if self.board[s] == self.DEFENDER}
        while True:
            inside = self._area([king], lambda s: s not in walls and s not in corners)
            if any(self.board[s] == self.ATTACKER for s in inside):
                return False
            if not any(self.board[s] == self.EMPTY for s in self._neighbours(king) if s in inside):
                return False  # the king must still be able to move
            outside = set(squares) - inside - walls
            lost = {(r, c) for r, c in walls
                    if {(r - 1, c), (r + 1, c)} <= outside or {(r, c - 1), (r, c + 1)} <= outside}
            if self.shieldwall:
                for side, inwards in self._edge_rows():
                    k = 0
                    while k < self.size:
                        row = []
                        while k < self.size and side[k] in walls:
                            row.append(k)
                            k += 1
                        if len(row) >= 2 and row[0] > 0 and row[-1] < self.size - 1 \
                                and side[row[0] - 1] in outside and side[row[-1] + 1] in outside \
                                and all((side[i][0] + inwards[0], side[i][1] + inwards[1]) in outside for i in row):
                            lost |= {side[i] for i in row}
                        k += 1
            if not lost:
                return True
            walls -= lost

    def _check_win(self):
        king_pos = np.where(self.board == self.KING)
        
        # If King is completely off the board, Attackers win
        if len(king_pos[0]) == 0:
            return self.ATTACKER
            
        kr, kc = king_pos[0][0], king_pos[1][0]
        
        # If King is in a corner, Defenders win
        corners = [(0, 0), (0, self.size-1), (self.size-1, 0), (self.size-1, self.size-1)]
        if (kr, kc) in corners or (self.escape_at_edge and self._on_edge((kr, kc))):
            return self.DEFENDER
            
        return None