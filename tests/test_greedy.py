"""
Tests for the greedy agent's look-ahead (greedy_agent.py).

    python -m pytest tests        # with pytest installed
    python tests/test_greedy.py   # without pytest
"""
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import board
import greedy_agent as G
from agent import move_reward
from constants import *

LETTERS = {"p": PAWN, "n": KNIGHT, "b": BISHOP, "r": ROOK, "q": QUEEN, "k": KING}

def from_fen(fen):
    """A board.Board from the piece placement and side to move of a FEN."""
    placement, turn = fen.split()[:2]
    sq = [0] * 64
    for r, row in enumerate(placement.split("/")):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                sq[(7 - r) * 8 + f] = LETTERS[ch.lower()] + (WHITE if ch.isupper() else BLACK)
                f += 1
    B = board.Board()
    B.setPosition(sq, WHITE if turn == "w" else BLACK)
    return B

def choices(B, depth, tries=60):
    """Every move the agent picked in `tries` seeded runs."""
    A = G.GreedyAgent(B, depth=depth)
    picked = set()
    for seed in range(tries):
        random.seed(seed)
        picked.add(B.moveName(A.choose_move(B.allLegalMoves())))
    return picked

def brute_force_scores(B, depth):
    """Each move's score by searching every line (no pruning)."""
    scores = []
    for m in B.allLegalMoves():
        g = G.gain(B, m)
        if depth > 1:
            B2 = board.Board(B)
            B2.makeMove(m)
            if not B2.game_over:
                g -= max(brute_force_scores(B2, depth - 1))
        scores.append(g)
    return scores

def random_positions(n, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        B = board.Board()
        for _ in range(rng.randrange(6, 50)):
            if B.game_over:
                break
            B.makeMove(rng.choice(B.allLegalMoves()))
        if not B.game_over:
            out.append(B)
    return out

def test_depth_1_is_the_old_greedy_agent():
    # same choice as the original rule (biggest move_reward, random tie
    # among them in move order) for the same random seed
    for B in random_positions(40, 1):
        moves = B.allLegalMoves()
        sign = 1.0 if B.toMove == WHITE else -1.0
        gains = []
        for m in moves:
            B2 = board.Board(B)
            B2.makeMove(m)
            gains.append(sign * move_reward(B2))
        best = [m for m, g in zip(moves, gains) if g == max(gains)]
        for seed in range(5):
            random.seed(seed)
            expected = random.choice(best)
            random.seed(seed)
            assert G.GreedyAgent(B).choose_move(moves) == expected

def test_pruned_search_matches_brute_force():
    # alpha-beta keeps exactly the moves a full search rates best
    for depth, n in ((2, 30), (3, 10)):
        for B in random_positions(n, 2):
            moves = B.allLegalMoves()
            scores = brute_force_scores(B, depth)
            best = {B.moveName(m) for m, s in zip(moves, scores) if s == max(scores)}
            picked = choices(B, depth, tries=30)
            assert picked <= best, (depth, str(B))
            if len(best) <= 3:
                assert picked == best, (depth, str(B))

def test_depth_2_sees_the_recapture():
    # Qd1xd5 wins a pawn, but e6xd5 then wins the queen
    B = from_fen("4k3/8/4p3/3p4/8/8/8/3QK3 w")
    assert "Qd1xd5" in choices(B, 1)
    for depth in (2, 3):
        assert "Qd1xd5" not in choices(B, depth)

def test_depth_3_finds_mate_in_two():
    # rook ladder: white has no mate in one, but Ra3a7 or Rh6h7 (2 of the 36
    # moves) mates next move whatever black plays
    B = from_fen("4k3/8/7R/8/6K1/R7/8/8 w")
    assert not any(B.checkmates(m) for m in B.allLegalMoves())
    assert choices(B, 3) == {"Ra3a7", "Rh6h7"}
    assert choices(B, 4) == {"Ra3a7", "Rh6h7"}
    # depth 1 can't tell the moves apart
    assert len(choices(B, 1)) > 2

def test_depth_must_be_positive():
    try:
        G.GreedyAgent(board.Board(), depth=0)
    except ValueError:
        return
    raise AssertionError("depth 0 was accepted")

if __name__ == "__main__":
    import time
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            t0 = time.time()
            try:
                test()
                print(f"PASS {name} ({time.time()-t0:.1f}s)")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
