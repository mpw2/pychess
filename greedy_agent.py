import random

import board
from agent import move_reward
from constants import *

class GreedyAgent:
    """
    Plays the move with the biggest immediate reward, using the same values
    as the agent's rewards: material won, and 100 for checkmate.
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
            gain = sign * move_reward(B_next) # reward for the mover
            if best_gain is None or gain > best_gain:
                best_gain = gain
                best_moves = [move]
            elif gain == best_gain:
                best_moves.append(move)

        return random.choice(best_moves)
