import random

import board
from agent import PIECE_VALUE, CHECKMATE_REWARD
from constants import *

class GreedyAgent:
    """
    Plays for material, looking `depth` moves ahead (counting both sides'
    moves), and assumes its opponent plays the same way.

    A move's gain is the material it wins (a capture, or a promotion's
    extra value) plus CHECKMATE_REWARD (100) for checkmate, the same
    values as the agent's rewards.

    depth 1: the move with the biggest gain (never considers replies).
    depth 2: gain minus the opponent's biggest gain in reply.
    depth 3: gain minus the opponent's best depth-2 score in reply, so the
             agent's own next move counts too. And so on: the score at
             depth d is gain minus the opponent's best depth d-1 score.

    A line stops early when the game ends (checkmate, stalemate or a draw).
    This is minimax over material. Alpha-beta pruning skips lines that
    can't change the choice, which gives the same moves as searching
    everything, only faster. Ties between equally good moves, which
    include all quiet moves at depth 1, are broken at random so its games
    don't repeat.
    """
    def __init__(self,env,depth=1):

        self.env = env
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.depth = depth

    def choose_move(self,moves):

        B = self.env
        gains = {m: gain(B,m) for m in moves}
        best = None
        best_moves = []
        # stronger-looking moves first, so pruning starts early
        for move in sorted(moves, key=lambda m: -gains[m]):
            g = gains[move]
            if self.depth == 1:
                score = g
            else:
                B_next = board.Board(B)
                B_next.makeMove(move)
                if B_next.game_over:
                    score = g
                elif best is None:
                    score = g - best_score(B_next, self.depth-1, -INF, INF)
                else:
                    # Only an exact score for a move at least as good as the
                    # best so far matters (to keep every tied move). The
                    # opponent's score s makes ours g - s, and g - s >= best
                    # exactly when s <= g - best, so the opponent's search
                    # may stop once s is past that by half a point (scores
                    # are whole numbers).
                    score = g - best_score(B_next, self.depth-1, -INF, g - best + 0.5)
            if best is None or score > best:
                best = score
                best_moves = [move]
            elif score == best:
                best_moves.append(move)

        # in the order the moves were given, so depth 1 picks exactly as before
        best_set = set(best_moves)
        return random.choice([m for m in moves if m in best_set])

INF = float("inf")

def gain(B,move):
    """Material the side to move wins with `move`, plus the checkmate reward."""
    frm,to,value,new_value,captured,cap_sq = B.moveEffects(move)
    g = PIECE_VALUE[(captured+1)//2] if captured else 0
    if new_value != value:
        g += PIECE_VALUE[(new_value+1)//2] - PIECE_VALUE[(value+1)//2]
    if B.checkmates(move):
        g += CHECKMATE_REWARD
    return g

def best_score(B,depth,alpha,beta):
    """
    The best score the side to move in B can reach over `depth` moves
    (gain minus the opponent's best score after it), searched with
    alpha-beta pruning. The game in B must not be over. A result inside
    (alpha, beta) is exact; one at or above beta only says it is at least
    that much, and one at or below alpha only that it is at most that much.
    """
    moves = B.allLegalMoves()
    gains = [gain(B,m) for m in moves]
    if depth == 1:
        return max(gains)
    best = -INF
    for g,move in sorted(zip(gains,moves), key=lambda x: -x[0]):
        B_next = board.Board(B)
        B_next.makeMove(move)
        if B_next.game_over:
            score = g
        else:
            # our score g - s is inside (alpha, beta) when s is inside
            # (g - beta, g - alpha)
            score = g - best_score(B_next, depth-1, g - beta, g - alpha)
        if score > best:
            best = score
            if best > alpha:
                alpha = best
                if alpha >= beta:
                    break
    return best
