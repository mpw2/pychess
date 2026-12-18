"""
Checks board.py's rules against python-chess (pip install chess), which
implements the full rules of chess:

  - perft: the number of move sequences to a given depth from well-known
    test positions full of castling, en passant, promotion and pin cases
  - random games: at every position, the same legal moves, check, castling
    rights, fifty-move counter and game result (checkmate, stalemate,
    threefold repetition, fifty-move rule) as python-chess

    python -m pytest tests        # with pytest installed
    python tests/test_rules.py    # without pytest

The tests are skipped if python-chess isn't installed.
"""
import os
import random
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)

def import_python_chess():
    """
    python-chess, or None if it isn't installed. The repository has its own
    chess.py, so its folder is left off the search path while importing.
    """
    saved = sys.path[:]
    shadow = sys.modules.pop("chess", None)
    sys.path[:] = [p for p in sys.path
                   if os.path.abspath(p or os.curdir) not in (ROOT, TESTS)]
    try:
        import chess
        return chess
    except ImportError:
        return None
    finally:
        sys.path[:] = saved
        if shadow is not None:
            sys.modules["chess"] = shadow

pychess = import_python_chess()

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import board
from constants import *

if pychess is not None:
    PIECE_CODE = {pychess.PAWN: PAWN, pychess.KNIGHT: KNIGHT, pychess.BISHOP: BISHOP,
                  pychess.ROOK: ROOK, pychess.QUEEN: QUEEN, pychess.KING: KING}

def skip_without_python_chess():
    if pychess is None:
        try:
            import pytest
            pytest.skip("python-chess not installed (pip install chess)")
        except ImportError:
            raise SkipTest()

class SkipTest(Exception):
    pass

def from_python_chess(cb):
    """A board.Board with the same position as the python-chess board cb."""
    sq = [0] * 64
    for s, piece in cb.piece_map().items():
        sq[s] = PIECE_CODE[piece.piece_type] + (WHITE if piece.color else BLACK)
    rights = 0
    for right, color, kingside in ((board.WHITE_KINGSIDE, pychess.WHITE, True),
                                   (board.WHITE_QUEENSIDE, pychess.WHITE, False),
                                   (board.BLACK_KINGSIDE, pychess.BLACK, True),
                                   (board.BLACK_QUEENSIDE, pychess.BLACK, False)):
        if (cb.has_kingside_castling_rights(color) if kingside
                else cb.has_queenside_castling_rights(color)):
            rights |= right
    B = board.Board()
    B.setPosition(sq, WHITE if cb.turn else BLACK,
                  cb.ep_square if cb.ep_square is not None else -1,
                  rights, cb.halfmove_clock)
    return B

def to_int_move(m):
    return board.encode_move(m.from_square, m.to_square,
                             PIECE_CODE[m.promotion] if m.promotion else 0)

def perft(B, depth):
    if depth == 1:
        return len(B.allLegalMoves())
    total = 0
    for m in B.allLegalMoves():
        B2 = board.Board(B)
        B2.makeMove(m)
        total += perft(B2, depth - 1)
    return total

# (FEN, perft counts for depth 1, 2, ...): standard test positions
PERFT_POSITIONS = [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", [20, 400, 8902]),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", [48, 2039, 97862]),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2812, 43238]),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", [6, 264, 9467]),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", [44, 1486, 62379]),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", [46, 2079, 89890]),
]

def test_perft():
    skip_without_python_chess()
    for fen, counts in PERFT_POSITIONS:
        B = from_python_chess(pychess.Board(fen))
        for depth, expected in enumerate(counts, 1):
            assert perft(B, depth) == expected, (fen, depth)

def expected_result(cb):
    if cb.is_checkmate():
        return board.CHECKMATE
    if cb.is_insufficient_material():
        return board.INSUFFICIENT_MATERIAL
    if cb.is_stalemate():
        return board.STALEMATE
    if cb.halfmove_clock >= 100:
        return board.FIFTY_MOVES
    if cb.is_repetition(3):
        return board.THREEFOLD_REPETITION
    return None

def test_random_games_match_python_chess():
    skip_without_python_chess()
    results = {}
    for game in range(100):
        rng = random.Random(5000 + game)
        cb = pychess.Board()
        B = board.Board()
        while True:
            where = (game, cb.fen())
            assert set(B.allLegalMoves()) == {to_int_move(m) for m in cb.legal_moves}, where
            assert B.inCheck() == cb.is_check(), where
            fresh = from_python_chess(cb)
            assert (B.sq, B.toMove, B.castling, B.halfmove) == \
                   (fresh.sq, fresh.toMove, fresh.castling, fresh.halfmove), where
            result = expected_result(cb)
            assert B.result == result, (where, B.result, result)
            if result is not None:
                if result == board.CHECKMATE:
                    assert B.winner == (BLACK if cb.turn else WHITE), where
                results[result] = results.get(result, 0) + 1
                break
            m = rng.choice(list(cb.legal_moves))
            move = to_int_move(m)
            assert B.parseMove(B.moveName(move)) == move, where
            cb.push(m)
            assert B.makeMove(move), where
    # the games should have ended in every possible way
    assert set(results) == {board.CHECKMATE, board.STALEMATE, board.INSUFFICIENT_MATERIAL,
                            board.THREEFOLD_REPETITION, board.FIFTY_MOVES}, results

def test_checkmates():
    skip_without_python_chess()
    for game in range(30):
        rng = random.Random(9000 + game)
        cb = pychess.Board()
        B = board.Board()
        while not B.game_over:
            for m in cb.legal_moves:
                cb.push(m)
                mate = cb.is_checkmate()
                cb.pop()
                assert B.checkmates(to_int_move(m)) == mate, (game, cb.fen(), m)
            m = rng.choice(list(cb.legal_moves))
            cb.push(m)
            B.makeMove(to_int_move(m))

def test_castling_rules():
    # can't castle out of, through or into check, or after the king or rook moved
    cases = [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"O-O", "O-O-O"}),
        ("r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1", {"O-O-O"}),
        ("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1", set()),
        ("r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1", {"O-O-O"}),   # f1 attacked
        ("r3k2r/8/8/8/8/8/4r3/R3K2R w KQkq - 0 1", set()),       # in check
        ("r3k2r/8/8/8/8/8/1r6/R3K2R w KQkq - 0 1", {"O-O", "O-O-O"}),  # only b1 attacked: allowed
        ("r3k2r/8/8/8/8/8/2r5/R3K2R w KQkq - 0 1", {"O-O"}),     # c1 attacked
        ("r3k2r/8/8/8/8/8/8/RN2K1NR w KQkq - 0 1", set()),       # pieces in the way
    ]
    for fen, expected in cases:
        if pychess is None:
            continue
        B = from_python_chess(pychess.Board(fen))
        castles = {B.moveName(m) for m in B.allLegalMoves() if B.moveName(m).startswith("O-")}
        assert castles == expected, (fen, castles)
    # playing a castling move moves the rook and loses the rights
    B = board.Board()
    for text in ["e2e4", "e7e5", "Ng1f3", "Nb8c6", "Bf1c4", "Bf8c5", "O-O"]:
        assert B.makeMove(B.parseMove(text)), text
    assert B.sq[6] == KING + WHITE and B.sq[5] == ROOK + WHITE and B.sq[7] == 0
    assert B.castling == board.BLACK_KINGSIDE | board.BLACK_QUEENSIDE

def test_insufficient_material():
    # (position, drawn?) checked against python-chess's rule
    cases = [
        ("8/8/8/4k3/8/8/8/4K3 w - - 0 1", True),       # kings only
        ("8/8/8/4k3/8/8/8/4KN2 w - - 0 1", True),      # king and knight
        ("8/8/8/4k3/8/8/8/4KB2 w - - 0 1", True),      # king and bishop
        ("8/8/8/4k3/8/8/8/3NKN2 w - - 0 1", False),    # two knights can mate (with help)
        ("8/8/8/4k1b1/8/8/8/4KB2 w - - 0 1", False),   # bishops on opposite colours (g5, f1)
        ("8/8/8/4kb2/8/8/8/4KB2 w - - 0 1", True),     # bishops on the same colour (f5, f1)
        ("8/8/8/4kn2/8/8/8/4KB2 w - - 0 1", False),    # bishop against knight
        ("8/8/8/4kq2/8/8/8/4KN2 w - - 0 1", False),    # the queen side can still mate
        ("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1", False),    # a pawn
        ("8/8/8/4k3/8/8/8/R3K3 w - - 0 1", False),     # a rook
    ]
    for fen, drawn in cases:
        if pychess is not None:
            assert pychess.Board(fen).is_insufficient_material() == drawn, fen
            B = from_python_chess(pychess.Board(fen))
            assert B.insufficientMaterial() == drawn, fen
            assert (B.result == board.INSUFFICIENT_MATERIAL) == drawn, fen
    # capturing the last piece that could mate ends the game at once:
    # white king e1 and knight c3, black king e8 and rook d5; Nc3xd5
    B = board.Board()
    sq = [0] * 64
    sq[4], sq[18], sq[60], sq[35] = KING + WHITE, KNIGHT + WHITE, KING + BLACK, ROOK + BLACK
    B.setPosition(sq, WHITE)
    assert B.result is None
    B.makeMove("Nc3xd5")
    assert B.result == board.INSUFFICIENT_MATERIAL and B.winner is None

def test_threefold_repetition():
    B = board.Board()
    shuffle = ["Ng1f3", "Ng8f6", "Nf3g1", "Nf6g8"]
    for text in shuffle * 2:
        assert not B.game_over
        B.makeMove(text)
    # the start position has now occurred three times
    assert B.result == board.THREEFOLD_REPETITION
    assert B.winner is None

if __name__ == "__main__":
    import time
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            t0 = time.time()
            try:
                test()
                print(f"PASS {name} ({time.time()-t0:.1f}s)")
            except SkipTest:
                print(f"SKIP {name}: python-chess not installed (pip install chess)")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
