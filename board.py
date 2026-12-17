from constants import *
import numpy as np

# Square names indexed as SQUARE_NAME[rank][file], e.g. SQUARE_NAME[3][4] == "e4"
SQUARE_NAME = [[FILE_NAME[j] + str(i+1) for j in range(BOARD_SIZE)]
               for i in range(BOARD_SIZE)]

# Piece type index used by move generation: (square value + 1) // 2
_PAWN, _KNIGHT, _BISHOP, _ROOK, _QUEEN, _KING = range(1, 7)
_PIECE_LETTER = {_KNIGHT: "N", _BISHOP: "B", _ROOK: "R", _QUEEN: "Q", _KING: "K"}

_KNIGHT_STEPS = ((2,1),(2,-1),(-2,1),(-2,-1),(1,2),(-1,2),(1,-2),(-1,-2))
_BISHOP_STEPS = ((1,1),(1,-1),(-1,1),(-1,-1))
_ROOK_STEPS = ((1,0),(-1,0),(0,1),(0,-1))
_QUEEN_STEPS = _ROOK_STEPS + _BISHOP_STEPS
_SLIDER_STEPS = {_BISHOP: _BISHOP_STEPS, _ROOK: _ROOK_STEPS, _QUEEN: _QUEEN_STEPS}
_PROMOTIONS = ("=Q","=R","=B","=N")
_PROMOTE_PIECE = {"Q": QUEEN, "R": ROOK, "B": BISHOP, "N": KNIGHT}

_parse_cache = {}

def parse_move(notation):
    """
    (from rank, from file, to rank, to file, is pawn move, promotion piece
    or None) for a move string, read the same way makeMove reads it.
    Results are cached: the same move strings come up over and over.
    """
    parsed = _parse_cache.get(notation)
    if parsed is None:
        ij12 = [0,0,0,0]
        c = 0
        isPawn = True
        promote = None
        isPromotion = False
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
        parsed = (ij12[1], ij12[0], ij12[3], ij12[2], isPawn, promote)
        _parse_cache[notation] = parsed
    return parsed

class Board:
    
    def __init__(self,position=None):
        if not position is None:
            # copying an existing position: copy rows directly
            self.squares = [row[:] for row in position.squares]
            self.moveNum = position.moveNum
            self.toMove = position.toMove
            self.enPassantTarget = position.enPassantTarget
            self.game_over = position.game_over
        else:
            self.squares = [[0 for j in range(BOARD_SIZE)] for i in range(BOARD_SIZE)]
            self.setUpPieces()
            self.moveNum = 0
            self.toMove = WHITE
            self.enPassantTarget = None
            self.game_over = False
        # what the most recent makeMove() captured / promoted (see makeMove)
        self.lastCaptured = 0
        self.lastPromotion = None

    def reset(self):
        self.squares = [[0 for j in range(BOARD_SIZE)] for i in range(BOARD_SIZE)]
        self.moveNum = 0
        self.setUpPieces()
        self.toMove = WHITE
        self.enPassantTarget = None
        self.game_over = False
        self.lastCaptured = 0
        self.lastPromotion = None

    def setUpPieces(self,position=None):
        if position is None:
            # set up starting position
            self.squares[0] = \
                    [ROOK,KNIGHT,BISHOP,QUEEN,KING,BISHOP,KNIGHT,ROOK]
            self.squares[1] = [PAWN]*8
            for i in range(BOARD_SIZE):
                self.squares[0][i] += WHITE
                self.squares[1][i] += WHITE
            self.squares[BOARD_SIZE-1] = \
                    [ROOK,KNIGHT,BISHOP,QUEEN,KING,BISHOP,KNIGHT,ROOK]
            self.squares[BOARD_SIZE-2] = [PAWN]*8
            for i in range(BOARD_SIZE):
                self.squares[BOARD_SIZE-1][i] += BLACK
                self.squares[BOARD_SIZE-2][i] += BLACK

        else:
            # set up position from tuple
            self.squares = [row[:] for row in position.squares]

    def allLegalMoves(self,turn=None):
        moves = []
        squares = self.squares
        for i in range(BOARD_SIZE):
            row = squares[i]
            for j in range(BOARD_SIZE):
                s = row[j]
                if s <= 0:
                    continue
                if not turn is None and (s+1) % 2 != turn:
                    continue
                moves.extend(self.legalMoves(i,j))
        return moves
                

    def legalMoves(self,i,j):
        # Moves are generated in the same order and notation as before:
        # pawns "e2e4"/"e4xd5"/"e7e8=Q", pieces "Ng1f3"/"Bf1xc4".
        if not (0 <= i < BOARD_SIZE and 0 <= j < BOARD_SIZE):
            return []
        sq = self.squares
        s = sq[i][j]
        if s <= 0:
            return []
        c = (s+1) % 2           # WHITE or BLACK, same rule as color()
        kind = (s+1) // 2
        src = SQUARE_NAME[i][j]
        moves = []

        if kind == _PAWN:
            if c == WHITE:
                d, start, promo_rank = 1, 1, BOARD_SIZE-2
            else:
                d, start, promo_rank = -1, BOARD_SIZE-2, 1
            i1 = i + d
            if not (0 <= i1 < BOARD_SIZE):
                return moves
            row1 = sq[i1]
            if row1[j] <= 0:
                moves.append(src + SQUARE_NAME[i1][j])
                if i == start and sq[i1+d][j] <= 0:
                    moves.append(src + SQUARE_NAME[i1+d][j])
            ep = self.enPassantTarget
            for j1 in (j+1, j-1):
                if not (0 <= j1 < BOARD_SIZE):
                    continue
                dst = SQUARE_NAME[i1][j1]
                t = row1[j1]
                if t > 0 and (t+1) % 2 != c:
                    moves.append(src + "x" + dst)
                if ep == dst:
                    moves.append(src + "x" + dst)
            if moves and i == promo_rank:
                moves = [m+p for m in moves for p in _PROMOTIONS]
            return moves

        prefix = _PIECE_LETTER[kind] + src
        if kind == _KNIGHT or kind == _KING:
            steps = _KNIGHT_STEPS if kind == _KNIGHT else _QUEEN_STEPS
            for io, jo in steps:
                i1 = i + io
                j1 = j + jo
                if not (0 <= i1 < BOARD_SIZE and 0 <= j1 < BOARD_SIZE):
                    continue
                t = sq[i1][j1]
                if t <= 0:
                    moves.append(prefix + SQUARE_NAME[i1][j1])
                elif (t+1) % 2 != c:
                    moves.append(prefix + "x" + SQUARE_NAME[i1][j1])
        else:
            for io, jo in _SLIDER_STEPS[kind]:
                i1 = i + io
                j1 = j + jo
                while 0 <= i1 < BOARD_SIZE and 0 <= j1 < BOARD_SIZE:
                    t = sq[i1][j1]
                    if t <= 0:
                        moves.append(prefix + SQUARE_NAME[i1][j1])
                    else:
                        if (t+1) % 2 != c:
                            moves.append(prefix + "x" + SQUARE_NAME[i1][j1])
                        break
                    i1 += io
                    j1 += jo

        return moves

    def makeMove(self,notation):
        # After a successful move, self.lastCaptured holds the square value
        # of the piece that was removed (0 if none) and self.lastPromotion
        # holds (old value, new value) for a promotion (None otherwise).
        # These let callers score a move without rescanning the board.
        self.lastCaptured = 0
        self.lastPromotion = None
        ij12 = [0,0,0,0]
        c = 0
        isPawn = True
        isCapture = False
        isPromotion = False
        for s in notation:
            if isPromotion:
                promoteTo = s
                continue
            if s in "NBRQK":
                isPawn = False
            elif s in "x":
                isCapture = True
            elif s in "=":
                isPromotion = True
            elif s in FILE_NAME:
                ij12[c] = FILE_NAME.index(s)
                c += 1
            else:
                ij12[c] = int(s)-1
                c += 1
        if c < 4:
            return False

        if isCapture:
            captured_piece = self.squares[ij12[3]][ij12[2]]
            if self.isPiece(captured_piece,KING):
                self.game_over = True

        if not self.hasPiece(ij12[1],ij12[0]):
            return False
        if self.color(ij12[1],ij12[0]) != self.toMove:
            return False

        captured = self.squares[ij12[3]][ij12[2]]
        # only a pawn moving onto the en passant square captures en passant
        if isPawn and SQUARE_NAME[ij12[3]][ij12[2]] == self.enPassantTarget:
            if self.toMove == WHITE:
                ep_i = ij12[3]-1
            else:
                ep_i = ij12[3]+1
            captured = self.squares[ep_i][ij12[2]]
            self.squares[ep_i][ij12[2]] = 0
        self.lastCaptured = captured if captured > 0 else 0

        self.enPassantTarget = None

        if isPawn and abs(ij12[3]-ij12[1]) > 1:
            if self.toMove == WHITE:
                self.enPassantTarget = SQUARE_NAME[ij12[3]-1][ij12[2]]
            else:
                self.enPassantTarget = SQUARE_NAME[ij12[3]+1][ij12[2]]

        value = self.squares[ij12[1]][ij12[0]]
        if isPromotion:
            c = WHITE
            if self.isColor(value,BLACK):
                c = BLACK
            if promoteTo == "Q":
                value = c + QUEEN
            elif promoteTo == "R":
                value = c + ROOK
            elif promoteTo == "B":
                value = c + BISHOP
            elif promoteTo == "N":
                value = c + KNIGHT
            if value != self.squares[ij12[1]][ij12[0]]:
                self.lastPromotion = (self.squares[ij12[1]][ij12[0]], value)

        self.squares[ij12[3]][ij12[2]] = value
        self.squares[ij12[1]][ij12[0]] = 0

        if self.toMove == WHITE:
            self.toMove = BLACK
        else:
            self.toMove = WHITE

        self.moveNum += 1

        return True

    def moveEffects(self,notation):
        """
        What makeMove(notation) would do, without changing the board:
        (from rank, from file, to rank, to file, value of the moving piece,
        value placed on the destination (differs for a promotion), value of
        the captured piece or 0, (rank, file) of the captured piece or None).
        Assumes a legal move for the side to move, as from allLegalMoves.
        """
        fi,fj,ti,tj,isPawn,promote = parse_move(notation)
        squares = self.squares
        value = squares[fi][fj]
        cap_i = ti
        if isPawn and SQUARE_NAME[ti][tj] == self.enPassantTarget:
            # en passant: the captured pawn is behind the destination
            cap_i = ti-1 if self.toMove == WHITE else ti+1
        captured = squares[cap_i][tj]
        new_value = value
        if promote is not None:
            new_value = (value+1)%2 + promote
        if captured > 0:
            return fi,fj,ti,tj,value,new_value,captured,(cap_i,tj)
        return fi,fj,ti,tj,value,new_value,0,None

    def moveName(self,move):
        """The written form of a move from this position, e.g. "Ng1f3"."""
        return move

    def parseMove(self,text):
        """The move written as `text` (as moveName writes it)."""
        return text

    def hasPiece(self,i,j):
        if i < 0 or i >= BOARD_SIZE:
            return False
        if j < 0 or j >= BOARD_SIZE:
            return False
        return ( self.squares[i][j] > 0 )

    def color(self,i,j):
        if not self.hasPiece(i,j):
            return None
        if (self.squares[i][j]+1) % 2 == WHITE:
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
        sq = np.asarray(self.squares).ravel()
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
    print( B.allLegalMoves() )
    print( B.makeMove("e2e4") )
    print( B.allLegalMoves() )
    print( B.legalMoves(*B.not2idx("f1")) )
    print( B.makeMove("Bf1c4") )

if __name__ == "__main__":
    main()
