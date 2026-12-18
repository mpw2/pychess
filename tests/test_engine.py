"""
Checks that the engine still behaves exactly as recorded in
tests/reference.json.gz (see engine_cases.py).

    python -m pytest tests        # with pytest installed
    python tests/test_engine.py   # without pytest

The chosen-move and training checks run the network, so on a different
machine or PyTorch version a near-tie can occasionally resolve differently;
the legal-move and encoding checks are exact everywhere.
"""
import gzip
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_cases as cases

import board
from constants import *

with gzip.open(cases.REFERENCE_FILE, "rt") as f:
    REFERENCE = json.load(f)

def test_legal_moves():
    for game, expected in enumerate(REFERENCE["legal_moves"]):
        assert cases.legal_move_case(game) == expected, f"game {game}"

def test_string_moves():
    # every legal move survives a round trip through its written form, and
    # playing a game with written moves gives the same positions
    for game in range(20):
        rng = random.Random(1000 + game)
        A = board.Board()
        S = board.Board()
        for ply in range(cases.MAX_PLIES):
            moves = A.allLegalMoves(A.toMove)
            if not moves or A.game_over:
                break
            for m in moves:
                assert A.parseMove(A.moveName(m)) == m, (game, A.moveName(m))
            m = rng.choice(moves)
            text = A.moveName(m)
            assert A.makeMove(m) and S.makeMove(text), (game, text)
            assert cases.position_key(A) == cases.position_key(S), (game, text)

def test_encodings():
    A = cases.make_agent()
    for game, expected in enumerate(REFERENCE["encodings"]):
        assert cases.encoding_case(A, game) == expected, f"game {game}"

def test_encodings_for_many_positions():
    # the multi-position encoder gives exactly the same rows as encoding
    # each position on its own
    import numpy as np
    A = cases.make_agent()
    for game in range(40):
        positions = [(board.Board(B), moves) for B, moves in cases.game_positions(game)]
        boards = [B for B, _ in positions]
        moves_lists = [moves for _, moves in positions]
        total = sum(len(m) for m in moves_lists)
        states = np.empty((total, cases.agent.INPUT_SIZE), dtype=np.float32)
        rewards = np.empty(total, dtype=np.float32)
        A.build_inputs_for_positions(boards, moves_lists, states, rewards)
        # build_move_inputs: move_inputs also adds the checkmate reward
        one = []
        for B, m in zip(boards, moves_lists):
            x = np.empty((len(m), cases.agent.INPUT_SIZE), dtype=np.float32)
            r = np.empty(len(m), dtype=np.float32)
            A.build_move_inputs(B, m, x, r)
            one.append((x, r))
        assert np.array_equal(states, np.concatenate([x for x, _ in one])), f"game {game}"
        assert np.array_equal(rewards, np.concatenate([r for _, r in one])), f"game {game}"

def test_score_replies_matches_full_network():
    # the incremental first layer gives the same values as the full forward
    # pass, with the network size used for real training
    import numpy as np, torch
    A = cases.make_agent(n_layers=2, layers_size=[768, 64], value_scale=cases.CHOICE_VALUE_SCALE)
    for game in range(10):
        positions = [(board.Board(B), moves) for B, moves in cases.game_positions(game)]
        boards = [B for B, _ in positions]
        moves_lists = [moves for _, moves in positions]
        total = sum(len(m) for m in moves_lists)
        states = np.empty((total, cases.agent.INPUT_SIZE), dtype=np.float32)
        rewards = np.empty(total, dtype=np.float32)
        A.build_inputs_for_positions(boards, moves_lists, states, rewards)
        with torch.no_grad():
            full = A.score_inputs(states, rewards, "q_network")
            fast = A.score_replies(boards, moves_lists, "q_network")
        assert torch.allclose(full, fast, rtol=1e-4, atol=1e-4), f"game {game}"

def test_played_q_value_matches_move_inputs():
    # training's Q value of the played move (built from the board after the
    # move) equals the same move's row from move_inputs (built from the
    # board before it), with the reward signed for the mover
    import numpy as np, torch
    A = cases.make_agent(value_scale=cases.CHOICE_VALUE_SCALE)
    for game in range(5):
        for B, moves in cases.game_positions(game):
            states, rewards = A.move_inputs(B, moves)
            sign = 1.0 if B.toMove == WHITE else -1.0
            with torch.no_grad():
                expected = sign * A.score_inputs(states, rewards, "q_network")
            after = []
            for m in moves:
                B2 = board.Board(B)
                B2.makeMove(m)
                after.append(B2)
            with torch.no_grad():
                got = A.get_played_q_values(after, [B.toMove]*len(moves),
                                            torch.from_numpy(sign * rewards))
            assert torch.allclose(got, expected, atol=1e-4), (game, B.moveNum)

def test_choices_one_ply():
    A = cases.make_agent(two_ply_search=False, value_scale=cases.CHOICE_VALUE_SCALE)
    for game, expected in enumerate(REFERENCE["choices_one_ply"]):
        assert cases.choice_case(A, game) == expected, f"game {game}"

def test_choices_two_ply():
    A = cases.make_agent(two_ply_search=True, value_scale=cases.CHOICE_VALUE_SCALE)
    for game, expected in enumerate(REFERENCE["choices_two_ply"]):
        assert cases.choice_case(A, game) == expected, f"game {game}"

def test_plays_mate_in_one():
    # white: 1.e4 e5 2.Bc4 Nc6 3.Qh5 Nf6 and Qh5xf7 is checkmate
    # black: 1.f3 e5 2.g4 and Qd8h4 is checkmate
    for opening, capture in ((["e2e4","e7e5","Bf1c4","Nb8c6","Qd1h5","Ng8f6"], "Qh5xf7"),
                             (["f2f3","e7e5","g2g4"], "Qd8h4")):
        for two_ply in (False, True):
            A = cases.make_agent(two_ply_search=two_ply, value_scale=cases.CHOICE_VALUE_SCALE)
            B = board.Board()
            for text in opening:
                assert B.makeMove(text), text
            A.env = B
            move = A.choose_move(B.allLegalMoves(B.toMove))
            assert B.moveName(move) == capture, (capture, two_ply, B.moveName(move))
            assert B.checkmates(move)

def test_loads_weights_without_castling_inputs():
    # weights saved before the castling inputs existed get zero weight for
    # them, so the network's values are unchanged
    import tempfile
    import numpy as np, torch
    import agent
    old = torch.nn.Sequential(torch.nn.Linear(agent.OLD_INPUT_SIZE, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 1))
    path = os.path.join(tempfile.mkdtemp(), "model.weights")
    torch.save(old.state_dict(), path)
    A = cases.make_agent()
    A.config.load_path = path
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        A2 = agent.Agent(board.Board(), A.config)
    x = np.zeros(agent.INPUT_SIZE, dtype=np.float32)
    board.Board().flatten(out=x)
    x[agent.TURN_INPUT] = 1
    x[agent.CASTLING_INPUT:] = 1
    with torch.no_grad():
        expected = old(torch.from_numpy(x[:agent.OLD_INPUT_SIZE]))
        for net in (A2.q_network, A2.target_network):
            assert torch.allclose(net(torch.from_numpy(x)), expected)

def check_training(two_ply_search, key):
    expected = REFERENCE[key]
    got = cases.training_case(two_ply_search)
    assert len(got["log"]) == len(expected["log"])
    for (loss, grad), (eloss, egrad) in zip(got["log"], expected["log"]):
        assert abs(loss - eloss) <= 1e-4 * max(abs(eloss), 1e-6)
        assert abs(grad - egrad) <= 1e-4 * max(abs(egrad), 1e-6)
    for name, value in expected["weights"].items():
        assert abs(got["weights"][name] - value) <= 1e-4 * max(abs(value), 1e-6), name

def test_training_one_ply():
    check_training(False, "training_one_ply")

def test_training_two_ply():
    check_training(True, "training_two_ply")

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
