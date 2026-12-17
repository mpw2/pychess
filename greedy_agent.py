import random

import board
from agent import material_change
from constants import *

class GreedyAgent:
    """
    Plays the move that wins the most material right now, using the same
    piece values as the agent's rewards (capturing the king counts 100).
    It looks one move ahead only, so it never considers the opponent's
    reply. Ties, which include every non-capturing move, are broken at
    random so its games don't repeat.
    """
    def __init__(self,env):

        self.env = env

    def choose_move(self,moves):

        sign = 1.0 if self.env.toMove == WHITE else -1.0
        best_gain = None
        best_moves = []
        for move in moves:
            B_next = board.Board(self.env)
            B_next.makeMove(move)
            gain = sign * material_change(B_next) # material won by the mover
            if best_gain is None or gain > best_gain:
                best_gain = gain
                best_moves = [move]
            elif gain == best_gain:
                best_moves.append(move)

        return random.choice(best_moves)
