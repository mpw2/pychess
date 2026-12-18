from constants import *
import numpy as np

# Squares are numbered 0-63: square = rank*8 + file, so a1 = 0, h1 = 7,
# a8 = 56 and h8 = 63 (the same order as the network's input encoding).
#
# A move is a single integer:
#
#     move = from_square + 64*to_square + 4096*promotion
#
# where promotion is the piece a pawn promotes to (KNIGHT, BISHOP, ROOK or
# QUEEN) or 0. Castling is written as the king's move, e.g. e1 to g1.
# Board.moveName() and Board.parseMove() convert moves to and from their
# written form ("e2e4", "Ng1f3", "e4xd5", "e7e8=Q", "O-O"), and makeMove()
# also accepts moves written as text.
#
# The board follows the full rules: allLegalMoves() returns only moves that
# don't leave the mover's king in check, castling is allowed while the
# king and rook haven't moved, and the game ends by checkmate, stalemate,
# insufficient material, threefold repetition or the fifty-move rule (see
# Board.result).

NUM_SQUARES = BOARD_SIZE*BOARD_SIZE

# SQUARE_NAMES[square], e.g. SQUARE_NAMES[28] == "e4"
SQUARE_NAMES = [FILE_NAME[s % BOARD_SIZE] + str(s // BOARD_SIZE + 1)
                for s in range(NUM_SQUARES)]
# SQUARE_NAME[rank][file], e.g. SQUARE_NAME[3][4] == "e4"
SQUARE_NAME = [SQUARE_NAMES[i*BOARD_SIZE:(i+1)*BOARD_SIZE] for i in range(BOARD_SIZE)]

def encode_move(from_square, to_square, promotion=0):
    return from_square | (to_square << 6) | (promotion << 12)

def move_from(move):
    return move & 63

def move_to(move):
    return (move >> 6) & 63

def move_promotion(move):
    return move >> 12

# Piece type index used by move generation: (square value + 1) // 2
_PAWN, _KNIGHT, _BISHOP, _ROOK, _QUEEN, _KING = range(1, 7)
_PIECE_LETTER = {_KNIGHT: "N", _BISHOP: "B", _ROOK: "R", _QUEEN: "Q", _KING: "K"}
_PROMOTE_PIECE = {"Q": QUEEN, "R": ROOK, "B": BISHOP, "N": KNIGHT}
_PROMOTE_LETTER = {QUEEN: "Q", ROOK: "R", BISHOP: "B", KNIGHT: "N"}
# promotions in the order they are generated, already shifted into place
_PROMOTION_BITS = tuple(p << 12 for p in (QUEEN, ROOK, BISHOP, KNIGHT))

_KNIGHT_STEPS = ((2,1),(2,-1),(-2,1),(-2,-1),(1,2),(-1,2),(1,-2),(-1,-2))
_BISHOP_STEPS = ((1,1),(1,-1),(-1,1),(-1,-1))
_ROOK_STEPS = ((1,0),(-1,0),(0,1),(0,-1))
_QUEEN_STEPS = _ROOK_STEPS + _BISHOP_STEPS

# Lookup tables, indexed by square. The directions keep the order above so
# moves come out in the same order as they always have.
def _step_targets(steps):
    table = []
    for s in range(NUM_SQUARES):
        i, j = divmod(s, BOARD_SIZE)
        table.append(tuple((i+di)*BOARD_SIZE + j+dj for di, dj in steps
                           if 0 <= i+di < BOARD_SIZE and 0 <= j+dj < BOARD_SIZE))
    return table

def _rays(steps):
    table = []
    for s in range(NUM_SQUARES):
        i, j = divmod(s, BOARD_SIZE)
        rays = []
        for di, dj in steps:
            ray = []
            i1, j1 = i+di, j+dj
            while 0 <= i1 < BOARD_SIZE and 0 <= j1 < BOARD_SIZE:
                ray.append(i1*BOARD_SIZE + j1)
                i1 += di
                j1 += dj
            if ray:
                rays.append(tuple(ray))
        table.append(tuple(rays))
    return table

def _pawn_captures(direction):
    # capture squares, file+1 first, then file-1; none from the last rank
    table = []
    for s in range(NUM_SQUARES):
        i, j = divmod(s, BOARD_SIZE)
        i1 = i + direction
        if not 0 <= i1 < BOARD_SIZE:
            table.append(())
            continue
        table.append(tuple(i1*BOARD_SIZE + j1 for j1 in (j+1, j-1) if 0 <= j1 < BOARD_SIZE))
    return table

_KNIGHT_TARGETS = _step_targets(_KNIGHT_STEPS)
_KING_TARGETS = _step_targets(_QUEEN_STEPS)
_SLIDER_RAYS = {_BISHOP: _rays(_BISHOP_STEPS), _ROOK: _rays(_ROOK_STEPS),
                _QUEEN: _rays(_QUEEN_STEPS)}
_PAWN_CAPTURES = {WHITE: _pawn_captures(1), BLACK: _pawn_captures(-1)}

# The 8 lines from each square, each as (squares in order, is diagonal).
def _lines():
    table = []
    for s in range(NUM_SQUARES):
        i, j = divmod(s, BOARD_SIZE)
        lines = []
        for di, dj in _QUEEN_STEPS:
            ray = []
            i1, j1 = i+di, j+dj
            while 0 <= i1 < BOARD_SIZE and 0 <= j1 < BOARD_SIZE:
                ray.append(i1*BOARD_SIZE + j1)
                i1 += di
                j1 += dj
            if ray:
                lines.append((tuple(ray), di != 0 and dj != 0))
        table.append(tuple(lines))
    return table

_LINES = _lines()
# _RAY_TOWARD[a][b] = (squares from a in b's direction, is diagonal), for
# every b on one of a's lines
_RAY_TOWARD = [{t: (ray, diagonal) for ray, diagonal in _LINES[s] for t in ray}
               for s in range(NUM_SQUARES)]

def _attacked(sq, s, by):
    """Whether any piece of colour `by` attacks square s on the board sq."""
    pawn = PAWN + by
    # a pawn of colour `by` attacks s from the squares a pawn of the other
    # colour would capture on from s
    for t in _PAWN_CAPTURES[1-by][s]:
        if sq[t] == pawn:
            return True
    knight = KNIGHT + by
    for t in _KNIGHT_TARGETS[s]:
        if sq[t] == knight:
            return True
    king = KING + by
    for t in _KING_TARGETS[s]:
        if sq[t] == king:
            return True
    queen, rook, bishop = QUEEN + by, ROOK + by, BISHOP + by
    for ray, diagonal in _LINES[s]:
        slider = bishop if diagonal else rook
        for t in ray:
            v = sq[t]
            if v > 0:
                if v == queen or v == slider:
                    return True
                break
    return False

# Castling rights, one bit each (Board.castling holds the rights left)
WHITE_KINGSIDE, WHITE_QUEENSIDE, BLACK_KINGSIDE, BLACK_QUEENSIDE = 1, 2, 4, 8
ALL_CASTLING = 15
# CASTLE_KEEP[square]: the rights that survive a move from or to the square.
# Moving the king, moving a rook from its corner, or capturing a rook in
# its corner loses the matching rights.
CASTLE_KEEP = [ALL_CASTLING] * NUM_SQUARES
CASTLE_KEEP[4] = ALL_CASTLING & ~(WHITE_KINGSIDE | WHITE_QUEENSIDE)
CASTLE_KEEP[0] = ALL_CASTLING & ~WHITE_QUEENSIDE
CASTLE_KEEP[7] = ALL_CASTLING & ~WHITE_KINGSIDE
CASTLE_KEEP[60] = ALL_CASTLING & ~(BLACK_KINGSIDE | BLACK_QUEENSIDE)
CASTLE_KEEP[56] = ALL_CASTLING & ~BLACK_QUEENSIDE
CASTLE_KEEP[63] = ALL_CASTLING & ~BLACK_KINGSIDE
# CASTLE_ROOK[king's destination] = (rook from, rook to) for a castling move
CASTLE_ROOK = {6: (7, 5), 2: (0, 3), 62: (63, 61), 58: (56, 59)}
# (right, king from, king to, rook from, squares that must be empty,
#  squares the king crosses or lands on, which must not be attacked)
_CASTLES = {
    WHITE: ((WHITE_KINGSIDE, 4, 6, 7, (5, 6), (5, 6)),
            (WHITE_QUEENSIDE, 4, 2, 0, (1, 2, 3), (3, 2))),
    BLACK: ((BLACK_KINGSIDE, 60, 62, 63, (61, 62), (61, 62)),
            (BLACK_QUEENSIDE, 60, 58, 56, (57, 58, 59), (59, 58))),
}

# Values of Board.result
CHECKMATE = "checkmate"
STALEMATE = "stalemate"
INSUFFICIENT_MATERIAL = "insufficient material"
THREEFOLD_REPETITION = "threefold repetition"
FIFTY_MOVES = "fifty-move rule"
_UNKNOWN = object()
# while a pawn, rook or queen is on the board, mate is still possible
_MATING_MATERIAL = (PAWN + WHITE, PAWN + BLACK, ROOK + WHITE, ROOK + BLACK,
                    QUEEN + WHITE, QUEEN + BLACK)

_START_SQUARES = (
    [p + WHITE for p in (ROOK,KNIGHT,BISHOP,QUEEN,KING,BISHOP,KNIGHT,ROOK)]
    + [PAWN + WHITE]*BOARD_SIZE
    + [0]*(NUM_SQUARES - 4*BOARD_SIZE)
    + [PAWN + BLACK]*BOARD_SIZE
    + [p + BLACK for p in (ROOK,KNIGHT,BISHOP,QUEEN,KING,BISHOP,KNIGHT,ROOK)]
)

_parse_cache = {}
_MISSING = object()

def parse_move(notation):
    """
    (from rank, from file, to rank, to file, is pawn move, promotion piece
    or None) for a move written as text, or None if it can't be read.
    Results are cached: the same move strings come up over and over.
    """
    parsed = _parse_cache.get(notation, _MISSING)
    if parsed is _MISSING:
        ij12 = [0,0,0,0]
        c = 0
        isPawn = True
        promote = None
        isPromotion = False
        try:
            for s in notation:
                if isPromotion:
                    promote = _PROMOTE_PIECE.get(s)
                    continue
                if s in "NBRQK":
                    isPawn = False
                elif s in "x":
                    pass
                elif s in "=":
                    isPromotion = True
                elif s in FILE_NAME:
                    ij12[c] = FILE_NAME.index(s)
                    c += 1
                else:
                    ij12[c] = int(s)-1
                    c += 1
            ok = c == 4 and all(0 <= x < BOARD_SIZE for x in ij12)
        except (ValueError, IndexError):
            ok = False
        parsed = (ij12[1], ij12[0], ij12[3], ij12[2], isPawn, promote) if ok else None
        _parse_cache[notation] = parsed
    return parsed

class _SquareRows:
    """
    board.squares[rank][file]: reads and writes go straight to the flat
    64-square list, so code written for the old 8x8 lists keeps working.
    """
    __slots__ = ("_sq",)
    def __init__(self, sq):
        self._sq = sq
    def __getitem__(self, i):
        if i < 0:
            i += BOARD_SIZE
        if not 0 <= i < BOARD_SIZE:
            raise IndexError(i)
        return _SquareRow(self._sq, i*BOARD_SIZE)
    def __len__(self):
        return BOARD_SIZE
    def __iter__(self):
        return (self[i] for i in range(BOARD_SIZE))

class _SquareRow:
    __slots__ = ("_sq", "_start")
    def __init__(self, sq, start):
        self._sq = sq
        self._start = start
    def _index(self, j):
        if j < 0:
            j += BOARD_SIZE
        if not 0 <= j < BOARD_SIZE:
            raise IndexError(j)
        return self._start + j
    def __getitem__(self, j):
        return self._sq[self._index(j)]
    def __setitem__(self, j, value):
        self._sq[self._index(j)] = value
    def __len__(self):
        return BOARD_SIZE
    def __iter__(self):
        return iter(self._sq[self._start:self._start+BOARD_SIZE])
    def __eq__(self, other):
        return list(self) == list(other)
    def __repr__(self):
        return repr(list(self))

class Board:
    """
    A chess position and the moves that led to it.

    sq:        the 64 squares (see the top of this file)
    toMove:    WHITE or BLACK
    ep:        en passant target square, -1 if none
    castling:  castling rights left (WHITE_KINGSIDE | ... bits)
    halfmove:  moves since the last capture or pawn move (fifty-move rule)
    history:   position keys since the last pawn move, capture or change of
               castling rights (threefold repetition)
    moveNum:   number of moves played

    Legal moves and the game result are worked out when first asked for
    and remembered until the next move.
    """

    def __init__(self,position=None):
        if not position is None:
            # copying an existing position
            self.sq = position.sq[:]
            self.moveNum = position.moveNum
            self.toMove = position.toMove
            self.ep = position.ep
            self.castling = position.castling
            self.halfmove = position.halfmove
            self.history = position.history[:]
            # same position, so the worked-out moves and result still apply
            self._legal = position._legal
            self._in_check = position._in_check
            self._result = position._result
        else:
            self.sq = _START_SQUARES[:]
            self.moveNum = 0
            self.toMove = WHITE
            self.ep = -1
            self.castling = ALL_CASTLING
            self.halfmove = 0
            self.history = []
            self._clear()
        # what the most recent makeMove() captured / promoted (see makeMove)
        self.lastCaptured = 0
        self.lastPromotion = None

    def _clear(self):
        """Forgets the worked-out moves and result (after the position changes)."""
        self._legal = None
        self._in_check = None
        self._result = _UNKNOWN

    def reset(self):
        self.sq = _START_SQUARES[:]
        self.moveNum = 0
        self.toMove = WHITE
        self.ep = -1
        self.castling = ALL_CASTLING
        self.halfmove = 0
        self.history = []
        self._clear()
        self.lastCaptured = 0
        self.lastPromotion = None

    def setPosition(self,sq,toMove,ep=-1,castling=0,halfmove=0,moveNum=0,history=()):
        """Sets up an arbitrary position (a list of 64 square values)."""
        self.sq = list(sq)
        self.toMove = toMove
        self.ep = ep
        self.castling = castling
        self.halfmove = halfmove
        self.moveNum = moveNum
        self.history = list(history)
        self._clear()
        self.lastCaptured = 0
        self.lastPromotion = None

    # ------------------------------------------------------------ game state

    @property
    def result(self):
        """
        How the game ended: CHECKMATE, STALEMATE, INSUFFICIENT_MATERIAL,
        THREEFOLD_REPETITION or FIFTY_MOVES, or None while it goes on.
        """
        if self._result is _UNKNOWN:
            moves = self._legalMoves()
            if not moves and self._in_check:
                self._result = CHECKMATE
            elif self.insufficientMaterial():
                self._result = INSUFFICIENT_MATERIAL
            elif not moves:
                self._result = STALEMATE
            elif self.halfmove >= 100:
                self._result = FIFTY_MOVES
            elif self.history and self.history.count(self.positionKey()) >= 2:
                self._result = THREEFOLD_REPETITION
            else:
                self._result = None
        return self._result

    def insufficientMaterial(self):
        """
        Whether neither side can ever checkmate, whatever is played (the
        same rule as python-chess). A side can't mate with only its king,
        with a king and one knight (unless the opponent has pieces other
        than queens, which could block its own king in), or with kings and
        bishops only when every bishop on the board stands on the same
        colour of square and there are no knights or pawns.
        """
        sq = self.sq
        # quick exit for almost every position
        for v in _MATING_MATERIAL:
            if v in sq:
                return False
        return self._cantMate(WHITE) and self._cantMate(BLACK)

    def _cantMate(self,c):
        sq = self.sq
        own = [v for v in sq if v > 0 and (v & 1) != c]
        other = [v for v in sq if v > 0 and (v & 1) == c]
        if KNIGHT + c in own:
            return len(own) <= 2 and all(v in (KING + 1 - c, QUEEN + 1 - c) for v in other)
        if BISHOP + c in own:
            bishop_squares = [s for s in range(NUM_SQUARES)
                              if sq[s] in (BISHOP + WHITE, BISHOP + BLACK)]
            same_colour = len({((s >> 3) + s) & 1 for s in bishop_squares}) == 1
            no_pawns_or_knights = not any(v in sq for v in (PAWN + WHITE, PAWN + BLACK,
                                                            KNIGHT + WHITE, KNIGHT + BLACK))
            return same_colour and no_pawns_or_knights
        return True

    @property
    def game_over(self):
        return self.result is not None

    @game_over.setter
    def game_over(self,value):
        # kept so older code that resets the flag still works
        self._clear()
        if value:
            self._result = "ended"

    @property
    def winner(self):
        """WHITE or BLACK after a checkmate, otherwise None."""
        if self.result == CHECKMATE:
            return BLACK if self.toMove == WHITE else WHITE
        return None

    def inCheck(self):
        """Whether the side to move is in check."""
        if self._in_check is None:
            self._legalMoves()
        return self._in_check

    def positionKey(self):
        """
        What has to match for two positions to count as the same for
        repetition: the pieces, the side to move, the castling rights, and
        the en passant square if an en passant capture is actually legal.
        """
        return (tuple(self.sq), self.toMove, self.castling, self._epKey())

    def _epKey(self):
        ep = self.ep
        if ep < 0:
            return -1
        pawn = PAWN + self.toMove
        king = self._kingSquare()
        for s in _PAWN_CAPTURES[1-self.toMove][ep]:
            if self.sq[s] == pawn and (king < 0 or self._safeAfter(s | ep << 6, king)):
                return ep
        return -1

    def _kingSquare(self):
        try:
            return self.sq.index(KING + self.toMove)
        except ValueError:
            return -1

    def setUpPieces(self,position=None):
        if position is None:
            self.sq = _START_SQUARES[:]
        else:
            self.sq = position.sq[:]

    @property
    def squares(self):
        """The board as squares[rank][file] (reads and writes the board)."""
        return _SquareRows(self.sq)

    @squares.setter
    def squares(self,rows):
        self.sq = [v for row in rows for v in row]

    @property
    def enPassantTarget(self):
        """The en passant target square's name, e.g. "e3", or None."""
        return SQUARE_NAMES[self.ep] if self.ep >= 0 else None

    @enPassantTarget.setter
    def enPassantTarget(self,name):
        self.ep = -1 if name is None else SQUARE_NAMES.index(name)

    def allLegalMoves(self,turn=None):
        """
        The legal moves of the side to move (`turn` defaults to it). Asking
        for the other side gives its moves as if it were its turn.
        """
        if turn is None or turn == self.toMove:
            return list(self._legalMoves())
        B = Board(self)
        B.toMove = turn
        B.ep = -1
        B._clear()
        return list(B._legalMoves())

    def legalMoves(self,i,j):
        """The legal moves of the piece on rank i, file j."""
        if not (0 <= i < BOARD_SIZE and 0 <= j < BOARD_SIZE):
            return []
        s = i*BOARD_SIZE + j
        v = self.sq[s]
        if v <= 0:
            return []
        return [m for m in self.allLegalMoves((v+1) % 2) if m & 63 == s]

    def _legalMoves(self):
        """
        The legal moves of the side to move (remembered until the next move;
        callers must not change the list).

        Each piece's moves are generated as usual and then filtered so the
        king is never left in check. When not in check this is cheap: only
        king moves (the destination must not be attacked), pinned pieces
        (they must stay on the line to their king) and en passant (which
        removes two pieces from a line) need testing. When in check, every
        move is tested by playing it on the squares and looking for attacks
        on the king.
        """
        if self._legal is not None:
            return self._legal
        sq = self.sq
        c = self.toMove
        enemy = 1 - c
        pseudo = self._pieceMovesAll()

        king = self._kingSquare()
        if king < 0:
            # no king (an unusual test position): nothing to keep safe
            self._in_check = False
            self._legal = pseudo
            return pseudo

        in_check = _attacked(sq, king, enemy)
        if in_check:
            legal = [m for m in pseudo if self._safeAfter(m, king)]
        else:
            pins = self._pins(king)
            ep = self.ep
            if not pins and ep < 0:
                # the usual case: only king moves need testing
                legal = [m for m in pseudo
                         if m & 63 != king or not _attacked(sq, (m >> 6) & 63, enemy)]
            else:
                legal = self._filterPinned(pseudo, king, pins)
            if self.castling:
                self._addCastling(legal, c, enemy)
        self._in_check = in_check
        self._legal = legal
        return legal

    def _filterPinned(self,pseudo,king,pins):
        """Legal moves when not in check but with pins or an en passant square."""
        sq = self.sq
        enemy = 1 - self.toMove
        ep = self.ep
        legal = []
        for m in pseudo:
            frm = m & 63
            to = (m >> 6) & 63
            if frm == king:
                if not _attacked(sq, to, enemy):
                    legal.append(m)
            elif to == ep and (sq[frm]+1) >> 1 == _PAWN:
                if self._safeAfter(m, king):
                    legal.append(m)
            elif frm in pins:
                if to in pins[frm]:
                    legal.append(m)
            else:
                legal.append(m)
        return legal

    def checkmates(self,move):
        """Whether `move` (a legal move of the side to move) gives checkmate."""
        if not self.givesCheck(move):
            return False
        B = Board(self)
        B.makeMove(move)
        return not B._hasEscape()

    def _hasEscape(self):
        """
        Whether the side to move, which is in check, has any legal move.
        Stops at the first one found, trying king moves first.
        """
        if self._legal is not None:
            return bool(self._legal)
        king = self._kingSquare()
        pseudo = self._pieceMovesAll()
        if king < 0:
            return bool(pseudo)
        for m in pseudo:
            if m & 63 == king and self._safeAfter(m, king):
                return True
        for m in pseudo:
            if m & 63 != king and self._safeAfter(m, king):
                return True
        return False

    def givesCheck(self,move):
        """Whether `move` (a legal move of the side to move) gives check."""
        sq = self.sq
        c = self.toMove
        try:
            enemy_king = sq.index(KING + 1 - c)
        except ValueError:
            return False
        frm = move & 63
        to = (move >> 6) & 63
        promotion = move >> 12
        v = sq[frm]
        kind = (v+1) >> 1
        if not ((kind == _PAWN and to == self.ep) or
                (kind == _KING and (to-frm == 2 or frm-to == 2))):
            return self._givesCheckSimple(frm, to, c + promotion if promotion else v,
                                          enemy_king)
        cap_sq = to
        if kind == _PAWN and to == self.ep:
            cap_sq = to-8 if c == WHITE else to+8
        old_to = sq[to]
        old_cap = sq[cap_sq]
        # play the move on the squares, test, and put everything back
        sq[cap_sq] = 0
        sq[to] = c + promotion if promotion else v
        sq[frm] = 0
        castle = kind == _KING and (to-frm == 2 or frm-to == 2)
        if castle:
            rf, rt = CASTLE_ROOK[to]
            sq[rt] = sq[rf]
            sq[rf] = 0
        check = _attacked(sq, enemy_king, c)
        if castle:
            sq[rf] = sq[rt]
            sq[rt] = 0
        sq[frm] = v
        sq[cap_sq] = old_cap
        sq[to] = old_to
        return check

    def _givesCheckSimple(self,frm,to,new_v,enemy_king):
        """
        givesCheck for a move that isn't en passant or castling: either the
        piece that lands on `to` attacks the king directly, or leaving
        `frm` opens a line from one of the mover's sliders to the king.
        """
        sq = self.sq
        c = self.toMove
        kind = (new_v+1) >> 1
        old_frm = sq[frm]
        old_to = sq[to]
        sq[frm] = 0
        sq[to] = new_v
        check = False
        if kind == _PAWN:
            check = enemy_king in _PAWN_CAPTURES[c][to]
        elif kind == _KNIGHT:
            check = enemy_king in _KNIGHT_TARGETS[to]
        elif kind != _KING:
            line = _RAY_TOWARD[enemy_king].get(to)
            if line is not None and (kind == _QUEEN or (kind == _BISHOP) == line[1]):
                for t in line[0]:
                    if sq[t] > 0:
                        check = t == to
                        break
        if not check:
            line = _RAY_TOWARD[enemy_king].get(frm)
            if line is not None:
                slider = BISHOP + c if line[1] else ROOK + c
                queen = QUEEN + c
                for t in line[0]:
                    w = sq[t]
                    if w > 0:
                        check = w == queen or w == slider
                        break
        sq[frm] = old_frm
        sq[to] = old_to
        return check

    def _pins(self,king):
        """{square of a pinned piece: squares it may move to (its pin line)}"""
        sq = self.sq
        c = self.toMove
        enemy = 1 - c
        queen, rook, bishop = QUEEN + enemy, ROOK + enemy, BISHOP + enemy
        pins = {}
        for ray, diagonal in _LINES[king]:
            own = -1
            for i, t in enumerate(ray):
                v = sq[t]
                if v > 0:
                    if (v+1) % 2 == c:
                        if own >= 0:
                            break
                        own = t
                    else:
                        if own >= 0 and (v == queen or v == (bishop if diagonal else rook)):
                            pins[own] = ray[:i+1]
                        break
        return pins

    def _safeAfter(self,move,king):
        """Whether the mover's king is safe after `move` (not castling)."""
        sq = self.sq
        frm = move & 63
        to = (move >> 6) & 63
        v = sq[frm]
        cap_sq = to
        if to == self.ep and (v+1) >> 1 == _PAWN:
            cap_sq = to-8 if self.toMove == WHITE else to+8
        old_to = sq[to]
        old_cap = sq[cap_sq]
        sq[cap_sq] = 0
        sq[to] = v
        sq[frm] = 0
        safe = not _attacked(sq, to if frm == king else king, 1 - self.toMove)
        sq[frm] = v
        sq[cap_sq] = old_cap
        sq[to] = old_to
        return safe

    def _addCastling(self,moves,c,enemy):
        """Appends the legal castling moves (only called when not in check)."""
        sq = self.sq
        king, rook = KING + c, ROOK + c
        for right, kf, kt, rf, empty, safe in _CASTLES[c]:
            if (self.castling & right and sq[kf] == king and sq[rf] == rook
                    and all(sq[s] == 0 for s in empty)
                    and not any(_attacked(sq, s, enemy) for s in safe)):
                moves.append(kf | kt << 6)

    def _pieceMovesAll(self):
        """
        Every move of the side to move's pieces by how each piece moves,
        before checking king safety. Pieces of the side to move have values
        whose lowest bit differs from toMove (white pieces are even).
        """
        sq = self.sq
        c = self.toMove
        ep = self.ep
        moves = []
        append = moves.append
        if c == WHITE:
            step, start, promo_rank = 8, 1, BOARD_SIZE-2
        else:
            step, start, promo_rank = -8, BOARD_SIZE-2, 1
        pawn_captures = _PAWN_CAPTURES[c]
        for s in range(NUM_SQUARES):
            v = sq[s]
            if v <= 0 or (v & 1) == c:
                continue
            kind = (v+1) >> 1
            if kind == _PAWN:
                fwd = s + step
                if not 0 <= fwd < NUM_SQUARES:
                    continue
                rank = s >> 3
                own = []
                if sq[fwd] <= 0:
                    own.append(s | fwd << 6)
                    if rank == start and sq[fwd+step] <= 0:
                        own.append(s | (fwd+step) << 6)
                for t in pawn_captures[s]:
                    tv = sq[t]
                    if (tv > 0 and (tv & 1) == c) or t == ep:
                        own.append(s | t << 6)
                if own and rank == promo_rank:
                    own = [m | p for m in own for p in _PROMOTION_BITS]
                moves.extend(own)
            elif kind == _KNIGHT or kind == _KING:
                for t in (_KNIGHT_TARGETS if kind == _KNIGHT else _KING_TARGETS)[s]:
                    tv = sq[t]
                    if tv <= 0 or (tv & 1) == c:
                        append(s | t << 6)
            else:
                for ray in _SLIDER_RAYS[kind][s]:
                    for t in ray:
                        tv = sq[t]
                        if tv <= 0:
                            append(s | t << 6)
                        else:
                            if (tv & 1) == c:
                                append(s | t << 6)
                            break
        return moves

    def makeMove(self,move):
        """
        Plays a move: an integer from allLegalMoves(), or a move written as
        text. Returns False (and changes nothing) if the move can't be read
        or the from square has no piece of the side to move.

        After a successful move, self.lastCaptured holds the square value of
        the piece that was removed (0 if none) and self.lastPromotion holds
        (old value, new value) for a promotion (None otherwise). These let
        callers score a move without rescanning the board.

        Only the piece's colour is checked, not full legality, so searches
        can play moves from allLegalMoves() quickly. Check `move in
        allLegalMoves()` first for moves from elsewhere (e.g. a person).
        """
        if isinstance(move, str):
            move = self.parseMove(move)
            if move is None:
                return False
        frm = move & 63
        to = (move >> 6) & 63
        promotion = move >> 12
        sq = self.sq
        value = sq[frm]
        if value <= 0 or (value+1) % 2 != self.toMove:
            return False
        self.lastCaptured = 0
        self.lastPromotion = None

        kind = (value+1) >> 1
        is_pawn = kind == _PAWN
        is_ep = is_pawn and to == self.ep
        captured = sq[to]
        castling = self.castling & CASTLE_KEEP[frm] & CASTLE_KEEP[to]

        # Repetition: positions before a pawn move, capture or change of
        # castling rights can never come back, so the history restarts.
        if is_pawn or captured > 0 or castling != self.castling:
            self.history = []
        else:
            self.history.append(self.positionKey())
        if is_pawn or captured > 0:
            self.halfmove = 0
        else:
            self.halfmove += 1
        self.castling = castling

        # only a pawn moving onto the en passant square captures en passant
        if is_ep:
            ep_sq = to-8 if self.toMove == WHITE else to+8
            captured = sq[ep_sq]
            sq[ep_sq] = 0
        if captured > 0:
            self.lastCaptured = captured

        # castling: the king moves two squares and the rook jumps over it
        if kind == _KING and (to-frm == 2 or frm-to == 2):
            rf, rt = CASTLE_ROOK[to]
            sq[rt] = sq[rf]
            sq[rf] = 0

        self.ep = -1
        if is_pawn and abs(to-frm) == 2*BOARD_SIZE:
            self.ep = (frm+to) >> 1

        new_value = value
        if promotion:
            new_value = (value+1) % 2 + promotion
            if new_value != value:
                self.lastPromotion = (value, new_value)

        sq[to] = new_value
        sq[frm] = 0

        if self.toMove == WHITE:
            self.toMove = BLACK
        else:
            self.toMove = WHITE

        self.moveNum += 1
        self._clear()

        return True

    def moveEffects(self,move):
        """
        What makeMove(move) would do, without changing the board:
        (from square, to square, value of the moving piece, value placed on
        the destination (differs for a promotion), value of the captured
        piece or 0, square of the captured piece or -1).
        Assumes a legal move for the side to move, as from allLegalMoves.
        """
        frm = move & 63
        to = (move >> 6) & 63
        promotion = move >> 12
        sq = self.sq
        value = sq[frm]
        cap_sq = to
        if to == self.ep and (value+1) >> 1 == _PAWN:
            # en passant: the captured pawn is behind the destination
            cap_sq = to-8 if self.toMove == WHITE else to+8
        captured = sq[cap_sq]
        new_value = value
        if promotion:
            new_value = (value+1) % 2 + promotion
        if captured > 0:
            return frm,to,value,new_value,captured,cap_sq
        return frm,to,value,new_value,0,-1

    def moveName(self,move):
        """The written form of a move from this position, e.g. "Ng1f3"."""
        frm = move & 63
        to = (move >> 6) & 63
        promotion = move >> 12
        kind = (self.sq[frm]+1) >> 1
        if kind == _KING and (to-frm == 2 or frm-to == 2):
            return "O-O" if to > frm else "O-O-O"
        if kind in _PIECE_LETTER:
            capture = "x" if self.sq[to] > 0 else ""
            return _PIECE_LETTER[kind] + SQUARE_NAMES[frm] + capture + SQUARE_NAMES[to]
        # pawn: a diagonal move is a capture (en passant included)
        capture = "x" if (frm & 7) != (to & 7) else ""
        name = SQUARE_NAMES[frm] + capture + SQUARE_NAMES[to]
        if promotion:
            name += "=" + _PROMOTE_LETTER[promotion]
        return name

    def parseMove(self,text):
        """The move written as `text` (as moveName writes it), or None."""
        castle = text.replace("0", "O")
        if castle in ("O-O", "O-O-O"):
            king = 4 if self.toMove == WHITE else 60
            return encode_move(king, king + (2 if castle == "O-O" else -2))
        parsed = parse_move(text)
        if parsed is None:
            return None
        fi,fj,ti,tj,isPawn,promote = parsed
        return encode_move(fi*BOARD_SIZE+fj, ti*BOARD_SIZE+tj, promote or 0)

    def hasPiece(self,i,j):
        if i < 0 or i >= BOARD_SIZE:
            return False
        if j < 0 or j >= BOARD_SIZE:
            return False
        return ( self.sq[i*BOARD_SIZE+j] > 0 )

    def color(self,i,j):
        if not self.hasPiece(i,j):
            return None
        if (self.sq[i*BOARD_SIZE+j]+1) % 2 == WHITE:
            return WHITE
        else:
            return BLACK
    
    def isPiece(self,a,b):
        return (a+1)//2 == (b+1)//2

    def isColor(self,a,b):
        if a == 0:
            return False
        return ((a+1)%2) == b

    def inBounds(self,i,j):
        r = True
        if (i < 0 or j < 0):
            r = False
        if (i >= BOARD_SIZE or j >= BOARD_SIZE):
            r = False
        return r

    def idx2not(self,i,j):
        if not self.inBounds(i,j):
            return "Out of bounds"
        fil = FILE_NAME[j]
        rnk = i+1
        return fil+str(rnk)

    def not2idx(self,a1):
        fil = FILE_NAME.index(a1[0])
        rnk = int(a1[1])-1
        return (rnk,fil)

    def flatten(self,out=None):
        """
        One-hot encoding of the board: NUM_PIECES entries per square, in
        rank-major order. If `out` is given (a float array with at least
        BOARD_SIZE*BOARD_SIZE*NUM_PIECES entries) it is filled in place.
        """
        n = BOARD_SIZE*BOARD_SIZE*NUM_PIECES
        if out is None:
            state = np.zeros(n, dtype=np.float32)
        else:
            state = out[:n]
            state[:] = 0.0
        sq = np.asarray(self.sq)
        occupied = np.flatnonzero(sq > 0)
        state[occupied*NUM_PIECES + sq[occupied] - 1] = 1.0
        return state

    def __str__(self):
        out = ""
        for i in range(BOARD_SIZE):
            for j in range(BOARD_SIZE):
                s = self.squares[BOARD_SIZE-i-1][j]
                if s == WHITE + PAWN:
                    out += "P"
                elif s == BLACK + PAWN:
                    out += "p"
                elif s == WHITE + KNIGHT:
                    out += "N"
                elif s == BLACK + KNIGHT:
                    out += "n"
                elif s == WHITE + BISHOP:
                    out += "B"
                elif s == BLACK + BISHOP:
                    out += "b"
                elif s == WHITE + ROOK:
                    out += "R"
                elif s == BLACK + ROOK:
                    out += "r"
                elif s == WHITE + QUEEN:
                    out += "Q"
                elif s == BLACK + QUEEN:
                    out += "q"
                elif s == WHITE + KING:
                    out += "K"
                elif s == BLACK + KING:
                    out += "k"
                else:
                    out += "."
                out += " "
            out += "\n"
        return out

    
    # def __str__(self):
    #     out = ""
    #     row1 = ""
    #     row2 = ""
    #     row3 = ""
    #     for i in range(BOARD_SIZE):
    #         for j in range(BOARD_SIZE):
    #             s = self.squares[BOARD_SIZE-i-1][j]
    #             piece_name = "."
    #             if self.isPiece(s,PAWN):
    #                 piece_name = FILE_NAME[j]
    #             elif self.isPiece(s,KNIGHT):
    #                 piece_name = "N"
    #             elif self.isPiece(s,BISHOP):
    #                 piece_name = "B"
    #             elif self.isPiece(s,ROOK):
    #                 piece_name = "R"
    #             elif self.isPiece(s,QUEEN):
    #                 piece_name = "Q"
    #             elif self.isPiece(s,KING):
    #                 piece_name = "K"

    #             if self.isColor(s,WHITE):
    #                 row1 += "---"
    #                 row2 += "-"+piece_name+"-"
    #                 row3 += "---"
    #             elif self.isColor(s,BLACK):
    #                 row1 += piece_name+piece_name+piece_name
    #                 row2 += piece_name+piece_name+piece_name
    #                 row3 += piece_name+piece_name+piece_name
    #             else:
    #                 row1 += "..."
    #                 row2 += "..."
    #                 row3 += "..."
    #         out += row1 + "\n"
    #         out += row2 + "\n"
    #         out += row3 + "\n"
    #         row1 = ""
    #         row2 = ""
    #         row3 = ""
    #     return out

    def __enter__(self):
        return self

def main():
    B = Board()
    assert( B.idx2not(1,1) == "b2" )
    assert( B.not2idx("a1") == (0,0) )
    print( [B.moveName(m) for m in B.allLegalMoves()] )
    print( B.makeMove("e2e4") )
    print( [B.moveName(m) for m in B.allLegalMoves()] )
    print( [B.moveName(m) for m in B.legalMoves(*B.not2idx("f1"))] )
    print( B.makeMove("Bf1c4") )

if __name__ == "__main__":
    main()
