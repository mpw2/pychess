"""
Times the engine's hot paths on fixed positions.

    python bench.py              # all benchmarks
    python bench.py --no-train   # skip the training run

Uses freshly initialised networks and its own settings, so results don't
depend on config.py or saved weights. Compare numbers on the same machine.
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests"))
import engine_cases as cases
import board

import torch

def positions(n_games=20, plies=(10, 80)):
    rng = random.Random(7)
    out = []
    for game in range(n_games):
        target = rng.randint(*plies)
        last = None
        for ply, (B, moves) in enumerate(cases.game_positions(game, max_plies=target)):
            last = B
        if last is not None:
            out.append(cases.board.Board(last))
    return out

def per_call(f, items, repeat):
    t0 = time.perf_counter()
    for _ in range(repeat):
        for x in items:
            f(x)
    return (time.perf_counter() - t0) / (repeat * len(items))

def main():
    torch.set_num_threads(1)
    pos = positions()
    one = cases.make_agent(two_ply_search=False)
    two = cases.make_agent(two_ply_search=True)
    # the network size config.py trains (the tests use a smaller one)
    big = dict(n_layers=2, layers_size=[768, 64])
    one_big = cases.make_agent(two_ply_search=False, **big)
    two_big = cases.make_agent(two_ply_search=True, **big)

    # Boards remember their legal moves and result once worked out, so each
    # call starts from a fresh copy without them.
    def fresh(B):
        B = board.Board(B)
        if hasattr(B, "_clear"):
            B._clear()
        return B
    def legal(B):
        fresh(B).allLegalMoves(B.toMove)
    def inputs(B):
        B = fresh(B)
        one.move_inputs(B, B.allLegalMoves(B.toMove))
    def choose(A):
        def f(B):
            B = fresh(B)
            A.env = B
            A.choose_move(B.allLegalMoves(B.toMove))
        return f

    rows = [
        ("legal move generation", per_call(legal, pos, 200)),
        ("move inputs for one position", per_call(inputs, pos, 100)),
        ("choose move, one-move", per_call(choose(one), pos, 50)),
        ("choose move, two-move search", per_call(choose(two), pos, 5)),
        ("  same, 768-64 network: one-move", per_call(choose(one_big), pos, 20)),
        ("  same, 768-64 network: two-move", per_call(choose(two_big), pos, 3)),
    ]
    for name, sec in rows:
        print(f"{name:34s} {sec*1e6:10.1f} us")

    if "--no-train" not in sys.argv:
        for two_ply in (False, True):
            t0 = time.perf_counter()
            cases.training_case(two_ply)
            label = "two-move" if two_ply else "one-move"
            print(f"{'training, ' + label:34s} {time.perf_counter()-t0:10.2f} s  ({cases.TRAIN_EPISODES} games)")

if __name__ == "__main__":
    main()
