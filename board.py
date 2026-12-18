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
# QUEEN) or 0. Board.moveName() and Board.parseMove() convert moves to and
# from their written form ("e2e4", "Ng1f3", "e4xd5", "e7e8=Q"), and
# makeMove() also accepts moves written as text.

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
    
    def __init__(self,position=None):
        if not position is None:
            # copying an existing position
            self.sq = position.sq[:]
            self.moveNum = position.moveNum
            self.toMove = position.toMove
            self.ep = position.ep
            self.game_over = position.game_over
        else:
            self.sq = _START_SQUARES[:]
            self.moveNum = 0
            self.toMove = WHITE
            self.ep = -1           # en passant target square, -1 if none
            self.game_over = False
        # what the most recent makeMove() captured / promoted (see makeMove)
        self.lastCaptured = 0
        self.lastPromotion = None

    def reset(self):
        self.sq = _START_SQUARES[:]
        self.moveNum = 0
        self.toMove = WHITE
        self.ep = -1
        self.game_over = False
        self.lastCaptured = 0
        self.lastPromotion = None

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
        moves = []
        sq = self.sq
        for s in range(NUM_SQUARES):
            v = sq[s]
            if v <= 0:
                continue
            if not turn is None and (v+1) % 2 != turn:
                continue
            self._pieceMoves(s,v,moves)
        return moves

    def legalMoves(self,i,j):
        if not (0 <= i < BOARD_SIZE and 0 <= j < BOARD_SIZE):
            return []
        s = i*BOARD_SIZE + j
        v = self.sq[s]
        if v <= 0:
            return []
        moves = []
        self._pieceMoves(s,v,moves)
        return moves

    def _pieceMoves(self,s,v,moves):
        """Appends the moves of the piece with value v on square s."""
        sq = self.sq
        c = (v+1) % 2           # WHITE or BLACK, same rule as color()
        kind = (v+1) >> 1

        if kind == _PAWN:
            rank = s >> 3
            if c == WHITE:
                fwd, step, start, promo_rank = s+8, 8, 1, BOARD_SIZE-2
            else:
                fwd, step, start, promo_rank = s-8, -8, BOARD_SIZE-2, 1
            if not 0 <= fwd < NUM_SQUARES:
                return
            own = []
            if sq[fwd] <= 0:
                own.append(s | fwd << 6)
                if rank == start and sq[fwd+step] <= 0:
                    own.append(s | (fwd+step) << 6)
            ep = self.ep
            for t in _PAWN_CAPTURES[c][s]:
                tv = sq[t]
                if tv > 0 and (tv+1) % 2 != c:
                    own.append(s | t << 6)
                if t == ep:
                    own.append(s | t << 6)
            if own and rank == promo_rank:
                own = [m | p for m in own for p in _PROMOTION_BITS]
            moves.extend(own)
            return

        if kind == _KNIGHT or kind == _KING:
            for t in (_KNIGHT_TARGETS[s] if kind == _KNIGHT else _KING_TARGETS[s]):
                tv = sq[t]
                if tv <= 0 or (tv+1) % 2 != c:
                    moves.append(s | t << 6)
            return

        for ray in _SLIDER_RAYS[kind][s]:
            for t in ray:
                tv = sq[t]
                if tv <= 0:
                    moves.append(s | t << 6)
                else:
                    if (tv+1) % 2 != c:
                        moves.append(s | t << 6)
                    break

    def makeMove(self,move):
        """
        Plays a move: an integer from allLegalMoves(), or a move written as
        text. Returns False (and changes nothing) if the move can't be read
        or the from square has no piece of the side to move.

        After a successful move, self.lastCaptured holds the square value of
        the piece that was removed (0 if none) and self.lastPromotion holds
        (old value, new value) for a promotion (None otherwise). These let
        callers score a move without rescanning the board.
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

        is_pawn = (value+1) >> 1 == _PAWN
        captured = sq[to]
        # only a pawn moving onto the en passant square captures en passant
        if is_pawn and to == self.ep:
            ep_sq = to-8 if self.toMove == WHITE else to+8
            captured = sq[ep_sq]
            sq[ep_sq] = 0
        if captured > 0:
            self.lastCaptured = captured
            if (captured+1) >> 1 == _KING:
                self.game_over = True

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
