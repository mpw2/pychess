"""
Shared helpers for the engine reference tests.

The reference file (tests/reference.json.gz) records what the engine did at
the time it was generated: legal moves, network inputs, chosen moves and a
short training run. tests/test_engine.py replays the same cases and checks
that the current code still does exactly the same, which lets the engine be
rewritten for speed without changing its behaviour.

Regenerate the reference (python tests/make_reference.py) only when a
change in behaviour is intended.
"""
import contextlib
import hashlib
import io
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

import agent
import board
import config
from constants import *

REFERENCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference.json.gz")

N_GAMES = 200           # random games for the legal-move check
MAX_PLIES = 300         # per random game
ENCODING_GAMES = 40     # games whose positions also get their network inputs checked
CHOICE_GAMES = 12       # games whose positions also get a chosen move checked
TRAIN_EPISODES = 8      # length of the short training run

# Training settings pinned for the tests, so editing config.py doesn't
# change the reference results.
TEST_SETTINGS = dict(
    num_episodes=TRAIN_EPISODES, batch_size=32, buffer_size=1000,
    target_update_freq=250, max_ep_len=200, learning_rate=0.001, gamma=0.99,
    learning_freq=10, learning_start=200, grad_clip=True, clip_val=100,
    eps_begin=0.05, eps_end=0.01, eps_nsteps=10000, n_layers=1, layers_size=[64],
    saving_freq=1000000, two_ply_search=False, eval_freq=0,
)

def game_positions(game, max_plies=MAX_PLIES):
    """
    Plays one random game (the same game every time for the same number)
    and yields (board, legal moves of the side to move) before each move.
    """
    rng = random.Random(1000 + game)
    B = board.Board()
    for ply in range(max_plies):
        moves = B.allLegalMoves(B.toMove)
        if not moves or B.game_over:
            return
        yield B, moves
        B.makeMove(rng.choice(moves))

def position_key(B):
    """Text fingerprint of a position: squares, side to move, en passant, game over."""
    rows = ",".join(str(v) for row in B.squares for v in row)
    return f"{rows}|{B.toMove}|{B.enPassantTarget}|{B.castling}|{B.halfmove}|{B.result}"

def names(B, moves):
    return [B.moveName(m) for m in moves]

def digest(h):
    return h.hexdigest()[:16]

def make_agent(value_scale=1.0, **overrides):
    """
    An Agent with freshly seeded random weights and the pinned test settings.
    value_scale multiplies the network's output layer: an untrained network
    gives values near zero, so material alone would decide every move and a
    change to how the network's values are used could go unnoticed.
    """
    settings = dict(TEST_SETTINGS, **overrides)
    cfg = config.config_simpleagent()
    if hasattr(cfg, "load_path"):
        del cfg.load_path
    for key, value in settings.items():
        setattr(cfg, key, value)
    out = tempfile.mkdtemp(prefix="pychess_test_") + "/"
    cfg.output_path = out
    cfg.model_output = out + "model.weights"
    torch.manual_seed(0)
    random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        A = agent.Agent(board.Board(), cfg)
    if value_scale != 1.0:
        with torch.no_grad():
            last = A.q_network[-1]
            last.weight.mul_(value_scale)
            last.bias.mul_(value_scale)
        A.update_target()
    return A

CHOICE_VALUE_SCALE = 30.0

# ---------------------------------------------------------------- cases

def legal_move_case(game):
    """Hash of every position and its legal moves (side to move, white, black, default)."""
    h = hashlib.sha1()
    n = 0
    for B, moves in game_positions(game):
        h.update(position_key(B).encode())
        for m in (moves, B.allLegalMoves(WHITE), B.allLegalMoves(BLACK), B.allLegalMoves()):
            h.update(("|".join(names(B, m)) + "\n").encode())
        n += 1
    return {"positions": n, "hash": digest(h)}

def encoding_case(A, game):
    """Hash of the network inputs and rewards for every position's moves."""
    h = hashlib.sha1()
    for B, moves in game_positions(game):
        states, rewards = A.move_inputs(B, moves)
        h.update(np.ascontiguousarray(states, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(rewards, dtype=np.float32).tobytes())
    return digest(h)

def choice_case(A, game):
    """The move the agent chooses in each position of a game."""
    chosen = []
    for B, moves in game_positions(game, max_plies=120):
        A.env = B
        chosen.append(B.moveName(A.choose_move(moves)))
    return chosen

def training_case(two_ply_search):
    """Losses, gradient norms and final weights of a short seeded training run."""
    A = make_agent(two_ply_search=two_ply_search)
    log = []
    update_step = A.update_step
    def logged(*args, **kwargs):
        result = update_step(*args, **kwargs)
        log.append([float(result[0]), float(result[1])])
        return result
    A.update_step = logged
    torch.manual_seed(1)
    random.seed(1)
    with contextlib.redirect_stdout(io.StringIO()):
        A.train()
    weights = {k: float(v.abs().sum()) for k, v in A.q_network.state_dict().items()}
    return {"log": log, "weights": weights}
