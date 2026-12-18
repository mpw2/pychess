import contextlib
import io
import os
import random
from multiprocessing import Pool

import torch

from constants import *
import board
from agent import Agent
from random_agent import RandomAgent
from greedy_agent import GreedyAgent
import config

N_GAMES = 100     # games per series (engine as white, then engine as black)
MAX_MOVES = 200   # a game still going after this many moves counts as drawn

# Number of worker processes playing games in parallel. Set the
# EVAL_WORKERS environment variable to override (1 = no extra processes).
N_WORKERS = int(os.environ.get("EVAL_WORKERS", os.cpu_count() or 1))

# Set to an integer for a reproducible evaluation (each game gets its own
# random seed derived from this); None gives a different run every time.
SEED = None

def make_players(B):
    """Players for the evaluation, all sharing the board B."""
    starter = RandomAgent(B)

    random_player = RandomAgent(B)
    #random_player = Agent(B,config.config_simpleagent(train_iter=13))
    #random_player = Agent(B,config.config_simpleagent_v2(train_iter=5))
    #random_player = GreedyAgent(B)            # depth=2, 3, ... to look further ahead

    engine = Agent(B,config.config_simpleagent())

    return starter, random_player, engine

# Each worker process builds its own board and players once, then plays
# many games with them.
_players = None

def init_worker(quiet=True):
    global _players
    # Games already run in parallel across processes; extra PyTorch threads
    # per process would only compete for the same cores.
    torch.set_num_threads(1)
    B = board.Board()
    if quiet:
        # don't repeat the agents' start-up messages for every worker
        with contextlib.redirect_stdout(io.StringIO()):
            _players = (B,) + make_players(B)
    else:
        _players = (B,) + make_players(B)

def play_game(args):
    """
    Plays one game and returns 0 if white won, 1 if black won, 2 if drawn.
    """
    engine_is_white, seed = args
    random.seed(seed)
    B, starter, random_player, engine = _players
    if engine_is_white:
        white, black = engine, random_player
    else:
        white, black = random_player, engine

    B.reset()

    # make 2 random moves first
    legal_moves = B.allLegalMoves(B.toMove)
    move = starter.choose_move(legal_moves)
    B.makeMove(move)
    legal_moves = B.allLegalMoves(B.toMove)
    move = starter.choose_move(legal_moves)
    B.makeMove(move)
    n = 1
    while(B.game_over == False):
        n += 1

        legal_moves = B.allLegalMoves(B.toMove)
        move1 = white.choose_move(legal_moves)

        B.makeMove(move1)

        if B.game_over:
            continue

        legal_moves = B.allLegalMoves(B.toMove)
        move2 = black.choose_move(legal_moves)

        B.makeMove(move2)

        if n >= MAX_MOVES:
            break

    # stalemate, insufficient material, repetition, the fifty-move rule
    # and MAX_MOVES are draws
    if B.winner == WHITE:
        return 0
    elif B.winner == BLACK:
        return 1
    else:
        return 2

def run_series(play, engine_is_white, rng):
    games = [(engine_is_white, rng.randrange(2**32)) for _ in range(N_GAMES)]
    win_record = [0,0,0]
    for t,result in enumerate(play(play_game, games), 1):
        win_record[result] += 1
        if t % 10 == 0:
            print(f"Game {t} of {N_GAMES}")

    if engine_is_white:
        title = "White == Engine, Black == Random"
    else:
        title = "White == Random, Black == Engine"
    print()
    print(f"Win Record ({title}): ")
    print(f"White: {win_record[0]}/{N_GAMES}")
    print(f"Black: {win_record[1]}/{N_GAMES}")
    print(f"Drawn: {win_record[2]}/{N_GAMES}")
    print()

def main():
    print("=== evaluate.py ===")

    rng = random.Random(SEED)

    # Build the players here first, so a problem such as a missing weights
    # file stops the script with its error. Inside the pool, a worker that
    # fails to start is silently replaced, over and over, and the script
    # just hangs.
    init_worker(quiet=False)

    if N_WORKERS <= 1:
        run_series(map, True, rng)
        run_series(map, False, rng)
        return

    print(f"Playing games in {N_WORKERS} worker processes")
    with Pool(N_WORKERS, initializer=init_worker) as pool:
        # imap_unordered hands out games as workers free up; results come
        # back in completion order, which doesn't matter for the tally
        play = lambda f, games: pool.imap_unordered(f, games)
        run_series(play, True, rng)
        run_series(play, False, rng)


if __name__ == "__main__":
    main()
