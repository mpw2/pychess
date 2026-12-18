"""
Checks the training logs: episodes.csv, eval.csv, config.json, the loss
average, and the test games against fixed opponents.

    python -m pytest tests
    python tests/test_progress.py
"""
import contextlib
import csv
import io
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_cases as cases

import board
from constants import *

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def short_run(**settings):
    """A short training run with the test games on; returns the agent and its update losses."""
    A = cases.make_agent(num_episodes=4, max_ep_len=60, learning_start=40,
                         learning_freq=5, eval_freq=2, eval_games=2,
                         eval_opponents=["random", "greedy1"], **settings)
    losses = []
    update_step = A.update_step
    def logged(*args, **kwargs):
        result = update_step(*args, **kwargs)
        losses.append(result[0])
        return result
    A.update_step = logged
    with contextlib.redirect_stdout(io.StringIO()):
        A.train()
    return A, losses

def test_training_logs():
    A, losses = short_run()
    out = A.config.output_path

    # the settings of the run
    with open(out + "config.json") as f:
        settings = json.load(f)
    assert settings["num_episodes"] == 4 and settings["eval_freq"] == 2

    # one row per game; the loss is averaged over that game's updates
    rows = read_csv(out + "episodes.csv")
    assert [int(r["episode"]) for r in rows] == [1, 2, 3, 4]
    assert sum(int(r["updates"]) for r in rows) == len(losses)
    i = 0
    for r in rows:
        n = int(r["updates"])
        if n == 0:
            assert r["avg_loss"] == ""
        else:
            expected = sum(losses[i:i+n]) / n
            assert math.isclose(float(r["avg_loss"]), expected, rel_tol=1e-4)
        i += n
    assert rows[-1]["t"] == str(int(rows[-1]["t"]))

    # tests at the start and after games 2 and 4
    evals = read_csv(out + "eval.csv")
    assert [int(r["episode"]) for r in evals] == [0, 2, 4]
    for r in evals:
        for name in ("random", "greedy1"):
            w, d, l = (int(r[f"{name}_{k}"]) for k in ("wins", "draws", "losses"))
            assert w + d + l == 2
            assert math.isclose(float(r[f"{name}_score"]), (w + d/2) / 2, abs_tol=1e-3)

def test_evaluation_leaves_training_state_alone():
    A = cases.make_agent()
    env = A.env
    env.makeMove(env.parseMove("e2e4"))
    random.seed(5)
    state = random.getstate()
    with contextlib.redirect_stdout(io.StringIO()):
        first = A.evaluate_against(["random", "greedy2"], 2, max_plies=40)
    assert random.getstate() == state
    assert A.env is env and env.moveNum == 1
    # the same games every time
    with contextlib.redirect_stdout(io.StringIO()):
        assert A.evaluate_against(["random", "greedy2"], 2, max_plies=40) == first

def test_evaluation_scores_mates():
    # an agent that always plays its first legal move against the greedy
    # agent: the greedy agent takes everything, so the agent can't win
    A = cases.make_agent()
    A.choose_move = lambda moves, inputs=None: moves[0]
    r = A.evaluate_against(["greedy1"], 4, max_plies=300)["greedy1"]
    assert r["wins"] == 0 and r["wins"] + r["draws"] + r["losses"] == 4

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
