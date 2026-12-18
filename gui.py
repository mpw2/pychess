#!/usr/bin/env python3
"""
Play chess against one of the agents in a window.

    python gui.py                          # you play white against the trained agent
    python gui.py --color black            # play black
    python gui.py --opponent greedy --depth 2
    python gui.py --opponent random
    python gui.py --opponent human         # both sides played by clicking
    python gui.py --train-iter 11          # agent weights from results/SimpleAgent_v3-11

Click one of your pieces to see where it can go: a dot marks a free
square and a ring marks a capture. Click one of those squares to move.
Clicking another of your pieces switches to it; clicking anywhere else,
or pressing Esc, cancels. When a pawn reaches the last rank, pick the
piece it becomes.

The last move is highlighted, and so is a king in check. The line under
the board shows whose turn it is and how the game ended.

Uses tkinter, which comes with Python. On Ubuntu or WSL you may need
`sudo apt install python3-tk`; on WSL the window opens through WSLg
(Windows 11).
"""
import argparse
import os
import random
import tkinter as tk

import board
from constants import *

SQUARE = SQUARE_PIXELS              # size of a square in pixels (the piece images are 64x64)
MARGIN = 22                         # room around the board for the coordinates
SELECTED_COLOR = "#f6f669"          # the piece you picked up
LAST_MOVE_COLOR = "#cdd26a"         # squares of the previous move
CHECK_COLOR = "#e04040"             # king in check
HINT_COLOR = "#1a4d1a"              # dots and rings for legal moves
PICKER_COLOR = "#8c8c8c"             # promotion picker (mid-grey suits both colours)

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
PIECE_FILES = {PAWN: "pawn", KNIGHT: "knight", BISHOP: "bishop",
               ROOK: "rook", QUEEN: "queen", KING: "king"}
PROMOTION_CHOICES = (QUEEN, ROOK, BISHOP, KNIGHT)

RESULT_TEXT = {
    board.STALEMATE: "Draw by stalemate",
    board.INSUFFICIENT_MATERIAL: "Draw by insufficient material",
    board.THREEFOLD_REPETITION: "Draw by threefold repetition",
    board.FIFTY_MOVES: "Draw by the fifty-move rule",
}

def color_name(color):
    return "White" if color == WHITE else "Black"

def make_opponent(name, B, depth, train_iter):
    """The engine that plays against you, or None for a second human."""
    if name == "human":
        return None
    if name == "random":
        from random_agent import RandomAgent
        return RandomAgent(B)
    if name == "greedy":
        from greedy_agent import GreedyAgent
        return GreedyAgent(B, depth=depth)
    if name == "agent":
        # imported here so the other opponents work without PyTorch
        from agent import Agent
        import config
        return Agent(B, config.config_simpleagent(train_iter=train_iter))
    raise ValueError(f"unknown opponent {name!r}")

class ChessGUI:
    def __init__(self, root, opponent_name="agent", human_color=WHITE, depth=1,
                 train_iter=None):
        self.root = root
        self.B = board.Board()
        self.human_color = human_color
        self.opponent = make_opponent(opponent_name, self.B, depth, train_iter)
        self.opponent_label = {"agent": "the agent", "greedy": f"greedy (depth {depth})",
                               "random": "random", "human": "human"}[opponent_name]
        # view the board from the human's side
        self.flipped = human_color == BLACK and self.opponent is not None

        self.selected = None      # square of the piece picked up
        self.targets = {}         # target square -> moves from the selected piece
        self.last_move = None
        self.promotion = None     # (target square, moves) while the picker is open
        self.thinking = False

        root.title("pychess")
        root.resizable(False, False)
        size = 2 * MARGIN + BOARD_SIZE * SQUARE
        self.canvas = tk.Canvas(root, width=size, height=size,
                                bg=BACKGROUND_COLOR, highlightthickness=0)
        self.canvas.pack()
        self.status = tk.Label(root, font=("TkDefaultFont", 12), anchor="w",
                               padx=MARGIN, pady=6, bg=BACKGROUND_COLOR, fg="white")
        self.status.pack(fill=tk.X)
        self.canvas.bind("<Button-1>", self.on_click)
        root.bind("<Escape>", lambda e: self.cancel())

        self.images = {}
        for kind, name in PIECE_FILES.items():
            for color, prefix in ((WHITE, "white"), (BLACK, "black")):
                path = os.path.join(ASSETS, f"{prefix}_{name}.png")
                self.images[kind + color] = tk.PhotoImage(file=path)

        self.redraw()
        self.maybe_engine_move()

    # ------------------------------------------------------------ geometry

    def square_xy(self, s):
        """Top-left pixel of square s on the canvas."""
        f, r = s % BOARD_SIZE, s // BOARD_SIZE
        col, row = (BOARD_SIZE-1-f, r) if self.flipped else (f, BOARD_SIZE-1-r)
        return MARGIN + col*SQUARE, MARGIN + row*SQUARE

    def square_at(self, x, y):
        """The square under pixel (x, y), or None outside the board."""
        col, row = (x - MARGIN) // SQUARE, (y - MARGIN) // SQUARE
        if not (0 <= col < BOARD_SIZE and 0 <= row < BOARD_SIZE):
            return None
        if self.flipped:
            return row*BOARD_SIZE + (BOARD_SIZE-1-col)
        return (BOARD_SIZE-1-row)*BOARD_SIZE + col

    # ------------------------------------------------------------ drawing

    def redraw(self):
        c = self.canvas
        c.delete("all")
        B = self.B
        check_square = None
        if B.inCheck():
            check_square = B.sq.index(KING + B.toMove)
        last = () if self.last_move is None else \
            (board.move_from(self.last_move), board.move_to(self.last_move))

        for s in range(BOARD_SIZE*BOARD_SIZE):
            x, y = self.square_xy(s)
            f, r = s % BOARD_SIZE, s // BOARD_SIZE
            color = DARK_SQUARE_COLOR if (f + r) % 2 == 0 else LIGHT_SQUARE_COLOR
            if s in last:
                color = LAST_MOVE_COLOR
            if s == self.selected:
                color = SELECTED_COLOR
            if s == check_square:
                color = CHECK_COLOR
            c.create_rectangle(x, y, x+SQUARE, y+SQUARE, fill=color, width=0)
            v = B.sq[s]
            if v > 0:
                c.create_image(x + SQUARE//2, y + SQUARE//2, image=self.images[v])

        # legal moves of the selected piece
        for t in self.targets:
            x, y = self.square_xy(t)
            cx, cy = x + SQUARE//2, y + SQUARE//2
            capture = B.sq[t] > 0 or (t == B.ep and (B.sq[self.selected]+1)//2 == 1)
            if capture:
                r = SQUARE//2 - 3
                c.create_oval(cx-r, cy-r, cx+r, cy+r, outline=HINT_COLOR, width=4)
            else:
                r = SQUARE//7
                c.create_oval(cx-r, cy-r, cx+r, cy+r, fill=HINT_COLOR, width=0)

        # coordinates
        for i in range(BOARD_SIZE):
            f = BOARD_SIZE-1-i if self.flipped else i
            x = MARGIN + i*SQUARE + SQUARE//2
            for y in (MARGIN//2, MARGIN + BOARD_SIZE*SQUARE + MARGIN//2):
                c.create_text(x, y, text=FILE_NAME[f], fill="white")
            r = i if self.flipped else BOARD_SIZE-1-i
            y = MARGIN + i*SQUARE + SQUARE//2
            for x in (MARGIN//2, MARGIN + BOARD_SIZE*SQUARE + MARGIN//2):
                c.create_text(x, y, text=str(r+1), fill="white")

        if self.promotion is not None:
            self.draw_promotion_picker()
        self.status.config(text=self.status_text())

    def draw_promotion_picker(self):
        """A column of the four pieces, starting at the promotion square."""
        to, _ = self.promotion
        x, y = self.square_xy(to)
        step = SQUARE if y == MARGIN else -SQUARE    # grow away from the edge
        color = self.B.toMove
        for i, kind in enumerate(PROMOTION_CHOICES):
            top = y + i*step
            self.canvas.create_rectangle(x, top, x+SQUARE, top+SQUARE,
                                         fill=PICKER_COLOR, outline="black", width=2)
            self.canvas.create_image(x + SQUARE//2, top + SQUARE//2,
                                     image=self.images[kind + color])

    def status_text(self):
        B = self.B
        if B.game_over:
            if B.winner is not None:
                return f"Checkmate: {color_name(B.winner)} wins"
            return RESULT_TEXT.get(B.result, "Game over")
        who = color_name(B.toMove)
        if self.opponent is not None:
            who = "Your move" if B.toMove == self.human_color else \
                  f"{self.opponent_label.capitalize()} is thinking..."
        else:
            who = f"{who} to move"
        if B.inCheck():
            who += " (check)"
        return who

    # ------------------------------------------------------------ input

    def human_to_move(self):
        if self.B.game_over or self.thinking:
            return False
        return self.opponent is None or self.B.toMove == self.human_color

    def on_click(self, event):
        if self.promotion is not None:
            self.pick_promotion(event.x, event.y)
            return
        s = self.square_at(event.x, event.y)
        if s is not None:
            self.click_square(s)
        else:
            self.cancel()

    def click_square(self, s):
        """Select a piece, move the selected piece to s, or cancel."""
        if not self.human_to_move():
            return
        if s in self.targets:
            moves = self.targets[s]
            if len(moves) > 1:
                # a promotion: let the player choose the piece
                self.promotion = (s, moves)
                self.redraw()
            else:
                self.play(moves[0])
            return
        v = self.B.sq[s]
        if v > 0 and (v+1) % 2 == self.B.toMove and s != self.selected:
            self.selected = s
            self.targets = {}
            for m in self.B.allLegalMoves():
                if board.move_from(m) == s:
                    self.targets.setdefault(board.move_to(m), []).append(m)
            self.redraw()
        else:
            self.cancel()

    def pick_promotion(self, x, y):
        to, moves = self.promotion
        sx, sy = self.square_xy(to)
        step = SQUARE if sy == MARGIN else -SQUARE
        self.promotion = None
        if sx <= x < sx + SQUARE:
            for i, kind in enumerate(PROMOTION_CHOICES):
                top = sy + i*step
                if top <= y < top + SQUARE:
                    for m in moves:
                        if board.move_promotion(m) == kind:
                            self.play(m)
                            return
        self.cancel()   # clicked outside the picker

    def cancel(self):
        self.selected = None
        self.targets = {}
        self.promotion = None
        self.redraw()

    # ------------------------------------------------------------ moves

    def play(self, move):
        self.B.makeMove(move)
        self.last_move = move
        self.selected = None
        self.targets = {}
        self.promotion = None
        self.redraw()
        self.maybe_engine_move()

    def maybe_engine_move(self):
        """Let the engine reply, after the window has shown the human's move."""
        if self.opponent is None or self.B.game_over or self.B.toMove == self.human_color:
            return
        self.thinking = True
        self.redraw()
        self.root.after(50, self.engine_move)

    def engine_move(self):
        move = self.opponent.choose_move(self.B.allLegalMoves())
        self.thinking = False
        self.play(move)

def parse_args():
    p = argparse.ArgumentParser(description="Play chess against one of the agents.")
    p.add_argument("--opponent", default="agent", choices=["agent", "greedy", "random", "human"],
                   help="who plays the other side (default: the trained agent)")
    p.add_argument("--color", default="white", choices=["white", "black"],
                   help="the side you play (default: white)")
    p.add_argument("--depth", type=int, default=1,
                   help="look-ahead depth for --opponent greedy (default: 1)")
    p.add_argument("--train-iter", type=int, default=None,
                   help="load the agent from results/SimpleAgent_v3-<N> instead of config.py's load_path")
    return p.parse_args()

def main():
    args = parse_args()
    root = tk.Tk()
    ChessGUI(root, args.opponent, WHITE if args.color == "white" else BLACK,
             args.depth, args.train_iter)
    root.mainloop()

if __name__ == "__main__":
    main()
