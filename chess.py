#!/usr/bin/env python3

import board
import random
from constants import *
from agent import Agent
from human_agent import HumanAgent
from random_agent import RandomAgent
import config

def main():
    print("=== chess.py ===")

    B = board.Board()

    starter = RandomAgent(B)

    player = HumanAgent(B)
    #player = RandomAgent(B)

    engine = Agent(B,config.config_simpleagent())

    #legal_moves = B.allLegalMoves(B.toMove)
    #move = starter.choose_move(legal_moves)
    #B.makeMove(move)
    #legal_moves = B.allLegalMoves(B.toMove)
    #move = starter.choose_move(legal_moves)
    #B.makeMove(move)

    n = 0
    while(B.game_over == False):
        n += 1
        
        legal_moves = B.allLegalMoves(B.toMove)

        move = None
        while(move is None):
            legal_moves = B.allLegalMoves(B.toMove)
            move = player.choose_move(legal_moves)
            if not move in legal_moves:
                move = None
                print("That is an illegal move")
        
        #move = engine.choose_move(legal_moves)

        move1 = B.moveName(move)
        B.makeMove(move)

        if B.game_over:
            print(f"{n}. {move1}")
            continue

        legal_moves = B.allLegalMoves(B.toMove)

        #move = None
        #while(move is None):
        #    move = player.choose_move()
        #    if not move in legal_moves:
        #        move = None
        #        print("That is an illegal move")
        
        move = engine.choose_move(legal_moves)

        move2 = B.moveName(move)
        B.makeMove(move)

        print(f"{n}. {move1} {move2}")

    print(B)
    if B.winner == WHITE:
        print("White wins by checkmate!")
    elif B.winner == BLACK:
        print("Black wins by checkmate!")
    else:
        print(f"Draw by {B.result}")


def test():
    B = board.Board()
    print(B)

    n = 0
    while(B.game_over == False):
    #for n in range(N):
        n += 1
        movelist = B.allLegalMoves(WHITE)
        move = random.choice(movelist)
        name = B.moveName(move)
        e = B.makeMove(move)
        if not e:
            print("Move failed...")
        move = name
        if B.game_over == True:
            print(str(n+1)+". "+move)
            continue
        movelist = B.allLegalMoves(BLACK)
        move2 = random.choice(movelist)
        name = B.moveName(move2)
        e = B.makeMove(move2)
        if not e:
            print("Move failed...")
        move2 = name
        print(str(n+1)+". "+move+" "+move2)


    B2 = board.Board(B)
    movelist = B2.allLegalMoves(WHITE)
    move = random.choice(movelist)
    name = B2.moveName(move)
    e = B2.makeMove(move)
    move = name
    
    print(B)

    print(move)
    print(B2)

    print("Game ended by", B.result)
    print("White # Legal Moves: ",len(B.allLegalMoves(WHITE)))
    print("Black # Legal Moves: ",len(B.allLegalMoves(BLACK)))

    # test en passant
    B3 = board.Board()
    B3.makeMove("e2e4")
    B3.makeMove("e7e6")
    B3.makeMove("e4e5")
    B3.makeMove("d7d5")
    B3.makeMove("e5xd6")
    B3.makeMove("f7f6")
    B3.makeMove("d6d7")
    B3.makeMove("Ke8f7")
    print([B3.moveName(m) for m in B3.legalMoves(*B3.not2idx("d7"))])
    B3.makeMove("d7xc8=Q")
    print([B3.moveName(m) for m in B3.legalMoves(*B3.not2idx("c8"))])
    print(B3)

if __name__ == "__main__":
    main()
