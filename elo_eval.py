"""
Estimates the agent's Elo rating by playing it against Stockfish at set
strengths (and against the random and greedy agents for reference).

Needs the python-chess package and a Stockfish binary:

    pip install chess
    sudo apt install stockfish

Examples:

    python elo_eval.py                          # default levels, 40 games each
    python elo_eval.py --games 100 --elo 1320 1500 1700
    python elo_eval.py --train-iter 11          # results/SimpleAgent_v3-11
    python elo_eval.py --player greedy          # rate the greedy agent instead
    python elo_eval.py --player greedy --greedy-depth 3   # ...looking 3 moves ahead
    python elo_eval.py --greedy 1 2 3           # greedy opponents of depth 1, 2 and 3
    python elo_eval.py --pgn games.pgn          # also save every game

How the games are run
---------------------
python-chess referees every game. On the agent's turn the position is
copied into a board.Board and the agent chooses among python-chess's legal
moves (which board.py's own legal moves match). Games end by checkmate, stalemate,
insufficient material, the 75-move or fivefold-repetition rules, a claimed
50-move or threefold-repetition draw, or MAX_MOVES moves (drawn).

The first OPENING_PLIES moves of each game are random, so games against the
same opponent don't repeat. The agent plays white in half of each match.

How the rating is worked out
----------------------------
Stockfish's UCI_Elo setting gives an opponent of known rating. A score s
(wins plus half the draws, as a fraction of games) against an opponent
rated R means a rating of about R - 400*log10(1/s - 1). The overall
estimate is the single rating that best explains the results against all
rated opponents together (maximum likelihood), with a 95% interval.

Treat the number as a rough guide rather than a rating comparable to
human or online ratings: Stockfish's UCI_Elo is calibrated for longer
games than are played here, a score near 0% or 100% says little (aim for
opponents the agent scores 20-80% against). It is good for comparing your own agents
on the same settings. Skill Level opponents and the random and greedy
agents have no official rating, so they are reported but not used in the
estimate.
"""
import argparse
import contextlib
import io
import math
import os
import random
import shutil
import multiprocessing

import sys

import torch

def _import_python_chess():
    """
    Imports the python-chess package. This repository has its own chess.py,
    which would otherwise be imported in its place, so the repository's
    folder is left off the search path while importing.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    saved_path = sys.path[:]
    sys.modules.pop("chess", None)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    try:
        import chess, chess.engine, chess.pgn
    except ImportError:
        raise SystemExit("elo_eval.py needs the python-chess package: pip install chess")
    finally:
        sys.path[:] = saved_path
    return chess

chess = _import_python_chess()

from constants import *
import board
from agent import Agent
from random_agent import RandomAgent
from greedy_agent import GreedyAgent
import config

MAX_MOVES = 200      # full moves; a game still going after this counts as drawn
OPENING_PLIES = 2    # random moves at the start of each game

# python-chess piece type (1-6) -> board.py piece constant
PIECE_CODE = {chess.PAWN: PAWN, chess.KNIGHT: KNIGHT, chess.BISHOP: BISHOP,
              chess.ROOK: ROOK, chess.QUEEN: QUEEN, chess.KING: KING}
PROMOTION_TYPE = {code: kind for kind, code in PIECE_CODE.items()}

# ------------------------------------------------------------ conversions

def load_position(B, cb):
    """Copies the python-chess board cb into the board.Board B."""
    sq = [0] * 64
    for s, piece in cb.piece_map().items():
        sq[s] = PIECE_CODE[piece.piece_type] + (WHITE if piece.color == chess.WHITE else BLACK)
    castling = 0
    for right, color, kingside in ((board.WHITE_KINGSIDE, chess.WHITE, True),
                                   (board.WHITE_QUEENSIDE, chess.WHITE, False),
                                   (board.BLACK_KINGSIDE, chess.BLACK, True),
                                   (board.BLACK_QUEENSIDE, chess.BLACK, False)):
        has = (cb.has_kingside_castling_rights(color) if kingside
               else cb.has_queenside_castling_rights(color))
        if has:
            castling |= right
    B.setPosition(sq,
                  WHITE if cb.turn == chess.WHITE else BLACK,
                  ep=cb.ep_square if cb.ep_square is not None else -1,
                  castling=castling,
                  halfmove=cb.halfmove_clock,
                  moveNum=2 * (cb.fullmove_number - 1) + (0 if cb.turn == chess.WHITE else 1))

def to_int_move(m):
    """python-chess Move -> board.py integer move (squares are numbered alike)."""
    promotion = PIECE_CODE[m.promotion] if m.promotion else 0
    return board.encode_move(m.from_square, m.to_square, promotion)

def to_chess_move(move):
    """board.py integer move -> python-chess Move."""
    promotion = board.move_promotion(move)
    return chess.Move(board.move_from(move), board.move_to(move),
                      PROMOTION_TYPE[promotion] if promotion else None)

# ------------------------------------------------------------ players

def make_player(name, B, train_iter, greedy_depth=1):
    """The player being rated, choosing moves for the shared board B."""
    if name == "agent":
        return Agent(B, config.config_simpleagent(train_iter=train_iter))
    if name == "greedy":
        return GreedyAgent(B, depth=greedy_depth)
    if name == "random":
        return RandomAgent(B)
    raise ValueError(f"unknown player {name!r}")

def player_move(player, B, cb):
    """The rated player's move in the python-chess position cb."""
    choices = list(cb.legal_moves)
    if len(choices) == 1:
        return choices[0]
    load_position(B, cb)
    moves = [to_int_move(m) for m in choices]
    return to_chess_move(player.choose_move(moves))

def opponent_spec(kind, value=None):
    """(label, rating or None, kind, setting) describing one opponent."""
    if kind == "elo":
        return (f"Stockfish Elo {value}", value, kind, value)
    if kind == "skill":
        return (f"Stockfish skill {value}", None, kind, value)
    if kind == "greedy":
        return (f"Greedy depth {value}", None, kind, value)
    return (kind.capitalize(), None, kind, None)

# ------------------------------------------------------------ workers

# Each worker process keeps its own board, player and Stockfish process.
_state = {}

def init_worker(settings, quiet=True):
    torch.set_num_threads(1)   # games already run in parallel across processes
    B = board.Board()
    out = io.StringIO() if quiet else None
    with (contextlib.redirect_stdout(out) if quiet else contextlib.nullcontext()):
        player = make_player(settings["player"], B, settings["train_iter"],
                             settings["greedy_depth"])
    # greedy opponents get a board of their own, one agent per depth
    _state.update(settings=settings, B=B, player=player, engine=None,
                  opponent_board=board.Board(), greedy_opponents={})

def get_engine():
    if _state["engine"] is None:
        engine = chess.engine.SimpleEngine.popen_uci(_state["settings"]["stockfish"])
        engine.configure({"Threads": 1, "Hash": 16})
        _state["engine"] = engine
    return _state["engine"]

def opponent_move(spec, cb, rng):
    _, _, kind, value = spec
    legal = list(cb.legal_moves)
    if kind == "random":
        return rng.choice(legal)
    if kind == "greedy":
        greedy = _state["greedy_opponents"].get(value)
        if greedy is None:
            greedy = GreedyAgent(_state["opponent_board"], depth=value)
            _state["greedy_opponents"][value] = greedy
        if len(legal) == 1:
            return legal[0]
        load_position(greedy.env, cb)
        return to_chess_move(greedy.choose_move([to_int_move(m) for m in legal]))
    engine = get_engine()
    if _state.get("engine_level") != (kind, value):
        if kind == "elo":
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": value, "Skill Level": 20})
        else:
            engine.configure({"UCI_LimitStrength": False, "Skill Level": value})
        _state["engine_level"] = (kind, value)
    limit = chess.engine.Limit(time=_state["settings"]["time"])
    return engine.play(cb, limit).move

def play_game(args):
    """
    Plays one game against the opponent `spec`. Returns (points for the
    rated player: 1, 0.5 or 0, PGN text or None).
    """
    spec, player_is_white, seed = args
    rng = random.Random(seed)
    random.seed(seed)          # the agents use the random module
    player, B = _state["player"], _state["B"]
    player_color = chess.WHITE if player_is_white else chess.BLACK

    cb = chess.Board()
    for _ in range(OPENING_PLIES):
        cb.push(rng.choice(list(cb.legal_moves)))

    while not cb.is_game_over(claim_draw=True) and cb.fullmove_number <= MAX_MOVES:
        if cb.turn == player_color:
            move = player_move(player, B, cb)
        else:
            move = opponent_move(spec, cb, rng)
        cb.push(move)

    outcome = cb.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        points = 0.5
    else:
        points = 1.0 if outcome.winner == player_color else 0.0

    pgn = None
    if _state["settings"]["pgn"]:
        game = chess.pgn.Game.from_board(cb)
        name = _state["settings"]["player_label"]
        game.headers["White"] = name if player_is_white else spec[0]
        game.headers["Black"] = spec[0] if player_is_white else name
        game.headers["Result"] = cb.result(claim_draw=True) if outcome else "1/2-1/2"
        if outcome is None:
            game.headers["Termination"] = f"adjudicated draw after {MAX_MOVES} moves"
        pgn = str(game)
    return points, pgn

# ------------------------------------------------------------ ratings

def elo_from_score(score, n, opponent_elo):
    """Rating and 95% half-width from a score fraction over n games."""
    s = min(max(score, 0.5 / n), 1 - 0.5 / n)   # keep 0% and 100% finite
    elo = opponent_elo - 400 * math.log10(1 / s - 1)
    half_width = 1.96 * 400 / math.log(10) * math.sqrt(1 / (n * s * (1 - s)))
    return elo, half_width

def fit_rating(results):
    """
    Maximum-likelihood rating from [(opponent elo, points, games), ...],
    counting a draw as half a win and half a loss. Returns (elo, 95% half-width).
    """
    def expected(r, opp):
        return 1 / (1 + 10 ** ((opp - r) / 400))
    def log_likelihood(r):
        total = 0.0
        for opp, points, n in results:
            p = min(max(expected(r, opp), 1e-12), 1 - 1e-12)
            total += points * math.log(p) + (n - points) * math.log(1 - p)
        return total
    best = max(range(-1000, 4001), key=log_likelihood)
    k = math.log(10) / 400
    info = sum(n * expected(best, opp) * (1 - expected(best, opp)) * k * k
               for opp, _, n in results)
    return best, 1.96 / math.sqrt(info)

# ------------------------------------------------------------ main

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--player", default="agent", choices=["agent", "greedy", "random"],
                   help="which player to rate (default: agent)")
    p.add_argument("--train-iter", type=int, default=None,
                   help="load results/SimpleAgent_v3-<N> instead of config.py's load_path")
    p.add_argument("--games", type=int, default=40,
                   help="games against each opponent, half with each colour (default: 40)")
    p.add_argument("--elo", type=int, nargs="*", default=[1320, 1500, 1700],
                   help="Stockfish UCI_Elo levels to play, 1320 or more (default: 1320 1500 1700)")
    p.add_argument("--skill", type=int, nargs="*", default=[0],
                   help="Stockfish Skill Level opponents (0-20, unrated; default: 0)")
    p.add_argument("--greedy-depth", type=int, default=1,
                   help="look-ahead depth of the rated greedy player, with --player greedy (default: 1)")
    p.add_argument("--greedy", type=int, nargs="*", default=[1],
                   help="depths of the greedy opponents (unrated; default: 1). "
                        "Depth 3 takes tens of ms per move, depth 4 can take seconds")
    p.add_argument("--no-baselines", action="store_true",
                   help="skip the games against the random and greedy agents")
    p.add_argument("--time", type=float, default=0.05,
                   help="Stockfish's thinking time per move in seconds (default: 0.05)")
    p.add_argument("--stockfish", default=shutil.which("stockfish") or "/usr/games/stockfish",
                   help="path to the Stockfish binary")
    p.add_argument("--workers", type=int, default=int(os.environ.get("EVAL_WORKERS", os.cpu_count() or 1)),
                   help="games played in parallel (default: number of CPUs)")
    p.add_argument("--pgn", default=None, help="save all games to this PGN file")
    p.add_argument("--seed", type=int, default=None, help="seed for a reproducible set of openings")
    return p.parse_args()

def main():
    args = parse_args()
    for elo in args.elo:
        if elo < 1320:
            raise SystemExit(f"Stockfish's UCI_Elo starts at 1320 (got {elo}); "
                             "use --skill for weaker Stockfish opponents")

    for depth in args.greedy + [args.greedy_depth]:
        if depth < 1:
            raise SystemExit(f"greedy depths start at 1 (got {depth})")

    opponents = []
    if not args.no_baselines:
        opponents += [opponent_spec("random")]
        opponents += [opponent_spec("greedy", d) for d in sorted(set(args.greedy))]
    opponents += [opponent_spec("skill", s) for s in args.skill]
    opponents += [opponent_spec("elo", e) for e in args.elo]

    label = args.player
    if args.player == "agent":
        label = f"SimpleAgent_v3-{args.train_iter}" if args.train_iter else "agent"
    elif args.player == "greedy":
        label = f"greedy depth {args.greedy_depth}"
    settings = dict(player=args.player, train_iter=args.train_iter, time=args.time,
                    stockfish=args.stockfish, pgn=bool(args.pgn), player_label=label,
                    greedy_depth=args.greedy_depth)

    print("=== elo_eval.py ===")
    # Set everything up here first, so a missing weights file or Stockfish
    # binary stops the script with its error instead of hanging the pool.
    init_worker(settings, quiet=False)
    if any(spec[2] in ("elo", "skill") for spec in opponents):
        get_engine()
        if args.workers > 1:
            # python-chess runs each engine from a background thread, which
            # must not be running when worker processes start
            _state["engine"].quit()
            _state["engine"] = None

    rng = random.Random(args.seed)
    pgn_file = open(args.pgn, "w") if args.pgn else None
    rated = []
    rows = []

    # "spawn" starts each worker as a fresh process instead of a copy of
    # this one, which is the safe choice with engine processes and threads
    pool = multiprocessing.get_context("spawn").Pool(
        args.workers, initializer=init_worker, initargs=(settings,)) \
        if args.workers > 1 else None
    try:
        for spec in opponents:
            games = [(spec, g % 2 == 0, rng.randrange(2**32)) for g in range(args.games)]
            run = pool.imap_unordered(play_game, games) if pool else map(play_game, games)
            record = [0, 0, 0]   # wins, draws, losses for the rated player
            for points, pgn in run:
                record[{1.0: 0, 0.5: 1, 0.0: 2}[points]] += 1
                if pgn_file:
                    pgn_file.write(pgn + "\n\n")
            wins, draws, losses = record
            points = wins + 0.5 * draws
            score = points / args.games
            line = f"{spec[0]:22s} +{wins:<3d} ={draws:<3d} -{losses:<3d} score {100*score:5.1f}%"
            if spec[1] is not None:
                elo, hw = elo_from_score(score, args.games, spec[1])
                line += f"   -> about {elo:5.0f} +/- {hw:.0f}"
                if score < 0.1 or score > 0.9:
                    line += "  (score too lopsided to say much)"
                rated.append((spec[1], points, args.games))
            print(line, flush=True)
            rows.append(line)
    finally:
        if pool:
            # Every result is in. Terminate rather than join: python-chess
            # keeps a worker alive until its engine is quit, and a worker
            # has no hook to do that on the way out. Each worker's Stockfish
            # exits when the worker does.
            pool.terminate()
            pool.join()
        if _state.get("engine") is not None:
            _state["engine"].quit()
            _state["engine"] = None
        if pgn_file:
            pgn_file.close()

    print()
    if rated:
        n_rated = sum(n for _, _, n in rated)
        points_rated = sum(p for _, p, _ in rated)
        if points_rated == 0:
            # no best-fit rating exists when every rated game was lost
            print(f"{label} lost all {n_rated} games against rated Stockfish levels, so its "
                  f"rating is below about {min(r for r, _, _ in rated)}; the Skill Level and "
                  f"baseline results above are the ones to compare agents by.")
        elif points_rated == n_rated:
            print(f"{label} won all {n_rated} games against rated Stockfish levels, so its "
                  f"rating is above about {max(r for r, _, _ in rated)}; add stronger --elo levels.")
        else:
            elo, hw = fit_rating(rated)
            print(f"Estimated rating of {label}: {elo} +/- {hw:.0f} (95%), "
                  f"from {n_rated} games against rated Stockfish levels")
        print(f"(Stockfish {args.time}s per move; see the notes at the top of elo_eval.py)")
    else:
        print("No rated opponents were played, so there is no rating estimate.")

if __name__ == "__main__":
    main()
