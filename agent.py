import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import itertools
import os
from pathlib import Path
import pickle
import random
import csv
import json
import time

from constants import *
import board
import config

from replay_buffer import ReplayBuffer
from schedule import LinearExploration, LinearSchedule
from greedy_agent import GreedyAgent
from random_agent import RandomAgent


# Network input: NUM_PIECES one-hot entries per square, then the side to
# move, then the castling rights left (white kingside, white queenside,
# black kingside, black queenside), all for the position after the move.
TURN_INPUT = BOARD_SIZE * BOARD_SIZE * NUM_PIECES
CASTLING_INPUT = TURN_INPUT + 1
INPUT_SIZE = CASTLING_INPUT + 4
# size before the castling inputs were added (older saved weights)
OLD_INPUT_SIZE = TURN_INPUT + 1


def signed_value(square):
    """Material value of a square's piece: positive for white, negative for black."""
    if square <= 0:
        return 0.0
    val = PIECE_VALUE[(square+1)//2]
    return val if (square+1) % 2 == WHITE else -val

# signed_value of every square value, for looking up many at once
SIGNED_VALUE = np.array([signed_value(v) for v in range(NUM_PIECES+1)],dtype=np.float32)

# board.CASTLE_KEEP and board.CASTLE_ROOK as arrays indexed by square
CASTLE_KEEP = np.array(board.CASTLE_KEEP,dtype=np.int64)
CASTLE_ROOK_FROM = np.zeros(BOARD_SIZE*BOARD_SIZE,dtype=np.int64)
CASTLE_ROOK_TO = np.zeros(BOARD_SIZE*BOARD_SIZE,dtype=np.int64)
for _king_to,(_rook_from,_rook_to) in board.CASTLE_ROOK.items():
    CASTLE_ROOK_FROM[_king_to] = _rook_from
    CASTLE_ROOK_TO[_king_to] = _rook_to

def material_change(B_after):
    """
    Change in material balance (white minus black) caused by the move just
    played on B_after, using what makeMove recorded. Equivalent to summing
    the material on the board before and after the move, without the scan.
    """
    out = -signed_value(B_after.lastCaptured)
    if B_after.lastPromotion is not None:
        old, new = B_after.lastPromotion
        out += signed_value(new) - signed_value(old)
    return out

def move_reward(B_after):
    """
    Reward for the move just played on B_after, positive for white: the
    material change, plus CHECKMATE_REWARD if it delivered checkmate.
    Stalemate and the other draws add nothing.
    """
    out = material_change(B_after)
    if B_after.result == board.CHECKMATE:
        out += CHECKMATE_REWARD if B_after.winner == WHITE else -CHECKMATE_REWARD
    return out

def castling_inputs(rights):
    """The four castling-right inputs for a Board.castling value."""
    return [float(rights >> b & 1) for b in range(4)]

class Agent:
    def __init__(self,env,config):
        
        self.env = env
        self.config = config

        n_layers = self.config.n_layers
        layers_size = self.config.layers_size

        input_size = INPUT_SIZE

        network = nn.Sequential()
        prev_size = input_size
        for i in range(n_layers):
            size = layers_size[i]
            network.append(nn.Linear(prev_size,size))
            network.append(nn.ReLU())
            prev_size = size
        network.append(nn.Linear(prev_size,1))
        self.q_network = network

        network = nn.Sequential()
        prev_size = input_size
        for i in range(n_layers):
            size = layers_size[i]
            network.append(nn.Linear(prev_size,size))
            network.append(nn.ReLU())
            prev_size = size
        network.append(nn.Linear(prev_size,1))
        self.target_network = network

        self.optimizer = torch.optim.Adam(self.q_network.parameters())
        self.memory = ReplayBuffer(self.config.buffer_size)
        #self.capture_memory = ReplayBuffer(self.config.buffer_size)

        # exploration strategy
        self.exp_schedule = LinearExploration(
           self.env, self.config.eps_begin, self.config.eps_end, self.config.eps_nsteps         
        )

        # output directory
        if not os.path.exists(self.config.output_path):
            os.makedirs(self.config.output_path)

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"Running model on device {self.device}")

        # load model weights if config option specified
        if hasattr(self.config, "load_path"):
            print("Loading parameters from file:", self.config.load_path)
            load_path = Path(self.config.load_path)
            state = torch.load(load_path, map_location="cpu")
            first = state["0.weight"]
            if first.shape[1] == OLD_INPUT_SIZE:
                # Weights saved before the castling inputs existed: those
                # inputs start with zero weight, so the network gives the
                # same values as before until training changes them.
                state["0.weight"] = torch.cat(
                    [first, torch.zeros(first.shape[0], INPUT_SIZE - OLD_INPUT_SIZE)], dim=1)
                print("Older weights without castling inputs: those start at zero")
            self.q_network.load_state_dict(state)
            print("Load successful!")

        # start the target network as an exact copy of the q network
        self.update_target()


    def get_network(self,network):
        if network == "q_network":
            return self.q_network
        elif network == "target_network":
            return self.target_network
        raise ValueError(f"unknown network {network}")

    def build_move_inputs(self,B,moves,states,rewards):
        """
        Writes the network input for the position after each move from B
        into the rows of `states`, and the material gain of the move into
        `rewards` (without the checkmate reward; see move_inputs).

        Every row starts as a copy of B's encoding. Board.moveEffects says
        what each move changes without copying the board or playing the
        move, so only those entries are switched off and on, in one batched
        assignment per call. For one position this per-move loop is
        faster than build_inputs_for_positions, whose NumPy calls have a
        fixed cost that only pays off over many moves.
        """
        n_sq = TURN_INPUT
        states[:,:n_sq] = B.flatten()
        states[:,TURN_INPUT] = (B.toMove+1)%2
        rights = B.castling
        states[:,CASTLING_INPUT:] = castling_inputs(rights)
        off_rows, off_cols, on_rows, on_cols = [], [], [], []
        for k,move in enumerate(moves):
            frm,to,value,new_value,captured,cap_sq = B.moveEffects(move)
            off_rows.append(k)
            off_cols.append(frm*NUM_PIECES + value-1)
            reward = 0.0
            if captured:
                off_rows.append(k)
                off_cols.append(cap_sq*NUM_PIECES + captured-1)
                reward -= signed_value(captured)
            on_rows.append(k)
            on_cols.append(to*NUM_PIECES + new_value-1)
            if new_value != value:
                reward += signed_value(new_value) - signed_value(value)
            if (value+1)//2 == 6 and abs(to-frm) == 2:
                # castling: the rook moves too
                rf,rt = board.CASTLE_ROOK[to]
                rook = B.sq[rf]
                off_rows.append(k)
                off_cols.append(rf*NUM_PIECES + rook-1)
                on_rows.append(k)
                on_cols.append(rt*NUM_PIECES + rook-1)
            lost = rights & ~(board.CASTLE_KEEP[frm] & board.CASTLE_KEEP[to])
            if lost:
                for b in range(4):
                    if lost >> b & 1:
                        off_rows.append(k)
                        off_cols.append(CASTLING_INPUT + b)
            rewards[k] = reward
        states[off_rows,off_cols] = 0.0
        states[on_rows,on_cols] = 1.0

    def reply_changes(self,boards,moves_lists):
        """
        What every move of several positions changes in the network input,
        worked out with array operations over all the moves together.

        Returns (counts, owner, base, off, on, extra, rewards):
            counts: number of moves of each position
            owner:  index of the position each move belongs to
            base:   (k, INPUT_SIZE) encoding of each position, with the turn
                    input already set for the side that moves next
            off:    input entry switched off by each move (the moving piece)
            on:     entry switched on by each move (the piece that lands,
                    promoted or not)
            extra:  (rows, entries, signs) for the further changes some
                    moves make: a captured piece switched off (en passant
                    included), the rook's move when castling, and castling
                    rights lost; sign -1 switches an entry off, +1 on
            rewards: material gain of each move
        Applying these to base[owner] gives exactly the encoding of the
        position after each move, without playing it.
        """
        counts = [len(m) for m in moves_lists]
        total = sum(counts)
        k = len(boards)
        sq = np.array([b.sq for b in boards],dtype=np.int64)        # (k, 64)
        to_move = np.array([b.toMove for b in boards],dtype=np.int64)
        ep = np.array([b.ep for b in boards],dtype=np.int64)
        rights = np.array([b.castling for b in boards],dtype=np.int64)
        owner = np.repeat(np.arange(k),counts)
        moves = np.fromiter(itertools.chain.from_iterable(moves_lists),
                            dtype=np.int64,count=total)
        frm = moves & 63
        to = (moves >> 6) & 63
        promotion = moves >> 12

        value = sq[owner,frm]
        kind = (value+1) >> 1
        # en passant: a pawn moving onto the target captures the pawn behind it
        cap_sq = to.copy()
        is_ep = (kind == 1) & (to == ep[owner])
        if is_ep.any():
            cap_sq[is_ep] += np.where(to_move[owner[is_ep]] == WHITE, -BOARD_SIZE, BOARD_SIZE)
        captured = sq[owner,cap_sq]
        new_value = np.where(promotion > 0, (value+1) % 2 + promotion, value)

        base = np.zeros((k,INPUT_SIZE),dtype=np.float32)
        pk,ps = np.nonzero(sq > 0)
        base[pk,ps*NUM_PIECES + sq[pk,ps]-1] = 1.0
        base[:,TURN_INPUT] = (to_move+1) % 2
        for b in range(4):
            base[:,CASTLING_INPUT+b] = rights >> b & 1

        off = frm*NUM_PIECES + value-1
        on = to*NUM_PIECES + new_value-1
        rows = np.arange(total)
        extra_rows, extra_cols, extra_signs = [], [], []
        def add(r, c, sign):
            if len(r):
                extra_rows.append(r)
                extra_cols.append(c)
                extra_signs.append(np.full(len(r), sign, dtype=np.float32))
        has_capture = captured > 0
        add(rows[has_capture], cap_sq[has_capture]*NUM_PIECES + captured[has_capture]-1, -1.0)
        castles = (kind == 6) & (np.abs(to-frm) == 2)
        if castles.any():
            rook_from = CASTLE_ROOK_FROM[to[castles]]
            rook_to = CASTLE_ROOK_TO[to[castles]]
            rook = sq[owner[castles],rook_from]
            add(rows[castles], rook_from*NUM_PIECES + rook-1, -1.0)
            add(rows[castles], rook_to*NUM_PIECES + rook-1, 1.0)
        lost = rights[owner] & ~(CASTLE_KEEP[frm] & CASTLE_KEEP[to])
        if lost.any():
            for b in range(4):
                lost_b = (lost >> b & 1) == 1
                add(rows[lost_b], np.full(int(lost_b.sum()), CASTLING_INPUT+b), -1.0)
        if extra_rows:
            extra = (np.concatenate(extra_rows), np.concatenate(extra_cols),
                     np.concatenate(extra_signs))
        else:
            extra = (np.zeros(0,dtype=np.int64),)*2 + (np.zeros(0,dtype=np.float32),)

        rewards = -SIGNED_VALUE[captured] \
                  + np.where(new_value != value,
                             SIGNED_VALUE[new_value] - SIGNED_VALUE[value], 0.0)
        return counts, owner, base, off, on, extra, rewards.astype(np.float32)

    def build_inputs_for_positions(self,boards,moves_lists,states,rewards):
        """
        build_move_inputs for several positions at once: the rows of
        `states` and `rewards` hold the moves of boards[0], then those of
        boards[1], and so on. See reply_changes.
        """
        if sum(len(m) for m in moves_lists) == 0:
            return
        counts, owner, base, off, on, extra, r = self.reply_changes(boards,moves_lists)
        start = 0
        for p,n in enumerate(counts):
            # a broadcast copy per position is faster than one gather
            states[start:start+n] = base[p]
            start += n
        rows = np.arange(len(owner))
        extra_rows, extra_cols, extra_signs = extra
        states[rows,off] = 0.0
        switch_off = extra_signs < 0
        states[extra_rows[switch_off],extra_cols[switch_off]] = 0.0
        states[rows,on] = 1.0
        states[extra_rows[~switch_off],extra_cols[~switch_off]] = 1.0
        rewards[:] = r

    def score_replies(self,boards,moves_lists,network):
        """
        Network value + material gain of every move of several positions,
        in the order build_inputs_for_positions lays them out. For use
        without gradients (inside torch.no_grad).

        Each input differs from its position's encoding in only a few
        entries, so the first layer is computed once per position and
        then corrected per move by subtracting the weight columns of the
        entries switched off and adding the one switched on. This replaces
        a (moves x inputs x hidden) product with (positions x inputs x
        hidden) plus a few column additions per move, the same idea as the
        "efficiently updatable" networks used by chess engines. The result
        equals the full forward pass up to float rounding.
        """
        counts, owner, base, off, on, extra, rewards = self.reply_changes(boards,moves_lists)
        net = self.get_network(network)
        first = net[0]
        cols = first.weight.t()                                  # (inputs, hidden)
        index = lambda a: torch.from_numpy(a).to(cols.device)
        h = first(np2torch(base))                                # (k, hidden)
        h = h[index(owner)]
        h -= cols[index(off)]
        h += cols[index(on)]
        extra_rows, extra_cols, extra_signs = extra
        if len(extra_rows):
            h.index_add_(0, index(extra_rows),
                         cols[index(extra_cols)] * index(extra_signs)[:,None])
        vals = net[1:](h).squeeze(-1)
        return vals + np2torch(rewards)

    def move_inputs(self,B,moves):
        """
        Network inputs and rewards for every move from B: the material gain
        plus CHECKMATE_REWARD (signed, positive for white) for a move that
        checkmates. Returns (states, rewards) with shapes (n, INPUT_SIZE)
        and (n,).
        """
        n = len(moves)
        states = np.empty((n,INPUT_SIZE),dtype=np.float32)
        rewards = np.empty(n,dtype=np.float32)
        self.build_move_inputs(B,moves,states,rewards)
        mate = CHECKMATE_REWARD if B.toMove == WHITE else -CHECKMATE_REWARD
        for k,move in enumerate(moves):
            if B.checkmates(move):
                rewards[k] += mate
        return states, rewards

    def score_inputs(self,states,rewards,network):
        """Network value + material gain for each row of a move_inputs result."""
        if len(rewards) == 0:
            return torch.zeros(0)
        states = np.asarray(states,dtype=np.float32)
        vals = self.get_network(network)(np2torch(states)).squeeze(-1)
        return vals + np2torch(rewards)

    def evaluate_moves(self,B,moves,network,inputs=None):
        """
        Scores every move in one batched forward pass. `inputs` can be a
        move_inputs(B,moves) result that was already built.
        """
        if inputs is None:
            inputs = self.move_inputs(B,moves)
        return self.score_inputs(*inputs,network)

    def evaluate(self,B,turn,network):
        state = np.empty(INPUT_SIZE,dtype=np.float32)
        B.flatten(out=state)
        state[TURN_INPUT] = turn
        state[CASTLING_INPUT:] = castling_inputs(B.castling)
        return self.get_network(network)(np2torch(state))

    def calculate_rewards(self,moves,B=None):
        if B is None:
            B = self.env
        rewards = np.zeros(np.size(moves))
        for i in range(np.size(moves)):
            rewards[i] = self.calculate_reward(moves[i],B=B)
        return rewards

    def calculate_reward(self,move,B=None):
        """
        Reward for playing `move` from B (default: the current position):
        the material change plus the checkmate reward, positive for white.
        """
        if B is None:
            B = self.env
        B_next = board.Board(B)
        B_next.makeMove(move)
        return move_reward(B_next)

    def choose_move(self,moves,inputs=None):
        if getattr(self.config,"two_ply_search",False):
            return self.choose_move_two_ply(moves)

        with torch.no_grad():
            vals = self.evaluate_moves(self.env,moves,"q_network",inputs)
        if self.env.toMove == BLACK:
            vals = -1.0*vals # Black wants to minimize
        best_move = moves[int(torch.argmax(vals))]
        return best_move

    def choose_move_two_ply(self,moves):
        """
        Two-move search: scores each move by its reward (material gain, plus
        the checkmate reward) plus the value after the opponent's best
        reply, all from the mover's point of view, and plays the best one.
        This is the same quantity the training targets use: reward + gamma
        * min over replies. A move that ends the game (checkmate, stalemate
        or a draw) is worth its reward alone.

        Every reply to every candidate move is encoded into one array and
        scored in a single forward pass.
        """
        factor = 1.0
        if self.env.toMove == BLACK:
            factor = -1.0
        gamma = self.config.gamma

        vals = np.zeros(len(moves))
        searched = []   # (candidate index, position after it, its replies)
        for i,m in enumerate(moves):
            B_next = board.Board(self.env)
            B_next.makeMove(m)
            vals[i] = factor * move_reward(B_next)
            if B_next.game_over:
                # the game is over: no reply to count
                continue
            searched.append((i,B_next,B_next.allLegalMoves()))

        if searched:
            counts = [len(next_moves) for _,_,next_moves in searched]
            with torch.no_grad():
                reply_vals = factor * self.score_replies(
                    [B_next for _,B_next,_ in searched],
                    [next_moves for _,_,next_moves in searched],
                    "q_network")
            # opponent's best reply = the minimum over each candidate's block
            starts = np.cumsum([0] + counts[:-1])
            best_replies = np.minimum.reduceat(reply_vals.cpu().numpy(),starts)
            idx = [i for i,_,_ in searched]
            vals[idx] += gamma * best_replies

        # vals are already from the mover's point of view, so no flip for black
        return moves[int(np.argmax(vals))]

    def get_q_values(self, state, color, network, move_inputs=None):
        """
        Args:
            state: (list)
                list of boards with len(state) = batch_size
            color: (list)
                list of colors that we are evaluating for
            network: (str)
                name of the network we want to use for the forward pass,
                either "q_network" or "target_network"
            move_inputs: (list, optional)
                move_inputs() result for each board, if already built
        
        Returns:
            out: (list)
                list of torch tensors with len(out) = batch_size
        """

        # Evaluate the moves of every board in the batch in a single
        # forward pass.
        if move_inputs is None:
            moves_lists = [s.allLegalMoves(s.toMove) for s in state]
            counts = [len(m) for m in moves_lists]
            total = sum(counts)
            states = np.empty((total,INPUT_SIZE),dtype=np.float32)
            rewards = np.empty(total,dtype=np.float32)
            self.build_inputs_for_positions(state,moves_lists,states,rewards)
        else:
            counts = [len(r) for _,r in move_inputs]
            total = sum(counts)
            if total > 0:
                states = np.concatenate([x for x,_ in move_inputs])
                rewards = np.concatenate([r for _,r in move_inputs])

        if total > 0:
            chunks = torch.split(self.score_inputs(states,rewards,network),counts)
        else:
            chunks = [torch.zeros(0) for _ in counts]

        out = []
        for q_vals,c in zip(chunks,color):
            if q_vals.numel() == 0:
                q_vals = torch.zeros(1) # would terminate prior so give zero value
            if c == BLACK:
                q_vals = -q_vals
            out.append(q_vals)

        return out

    def get_played_q_values(self, next_state, color, rewards):
        """
        Q value of the move that was actually played in each transition.

        Q(s,a) is the network's value of the position after the move plus
        the move's material gain, signed for the side that moved. The
        position after the move is next_state, and the stored reward is
        already signed for the mover, so each Q value needs only one
        network row: sign(color) * V(next_state) + reward.

        Args:
            next_state: (list) boards after the move, len = batch_size
            color: (list) side that made the move in each transition
            rewards: (tensor) stored rewards, shape (batch_size,)

        Returns:
            out: (tensor) shape (batch_size,)
        """
        n = len(next_state)
        states = np.empty((n,INPUT_SIZE),dtype=np.float32)
        for k,(sp,c) in enumerate(zip(next_state,color)):
            sp.flatten(out=states[k])
            states[k,TURN_INPUT] = (c+1)%2   # side to move after the move
            states[k,CASTLING_INPUT:] = castling_inputs(sp.castling)
        vals = self.q_network(np2torch(states)).squeeze(-1)
        sign = torch.tensor([-1.0 if c == BLACK else 1.0 for c in color])
        return sign*vals + rewards

    def update_target(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def calc_loss(
            self,
            q_samples,
            target_q_values,
            rewards,
            done_mask
            ):
        """
        q_samples: (tensor) Q value of the played move, shape (batch_size,)
        target_q_values: (list) target-network Q values of every move from
            the next position, one tensor per transition
        """

        gamma = self.config.gamma

        tmp = [qt.numel() for qt in target_q_values]
        if not all(tmp):
            for i in range(len(target_q_values)):
                if tmp[i] == 0:
                    target_q_values[i] = torch.zeros(1)

        q_targets = gamma * torch.tensor([torch.min(qt) for qt in target_q_values])
        q_targets = rewards + torch.bitwise_not(done_mask).to(torch.float32) * q_targets

        result = F.mse_loss(q_samples,q_targets)
        return result
    
    # def build(self):
    #     if hasattr(self.config, "load_path"):
    #         print("Loading parameters from file:", self.config.load_path)
    #         load_path = Path(self.config.load_path)
    #         self.q_network.load_state_dict(torch.load(load_path, map_location="cpu"))
    #         print("Load successful!")
    #     else:
    #         print("Initializing parameters randomly")

    #         def init_weights(m):
    #             if hasattr(m, "weight"):
    #                 nn.init.xavier_uniform_(m.weight, gain=2** (1.0 / 2))
    #             if hasattr(m, "bias"):
    #                 nn.init.zeros(m.bias)

    #         self.q_network.apply(init_weights)
    #     self.q_network = self.q_network.to(self.device)
    #     self.target_network = self.target_network.to(self.device)
    #     self.add_optimizer()

    def update_step(self, t, replay_buffer, lr):
        s_batch, sp_batch, a_batch, r_batch, done_mask_batch, sp_inputs = \
                replay_buffer.sample(self.config.batch_size)
        if any(x is None for x in sp_inputs):
            sp_inputs = None   # rebuild them from the boards
        
        done_mask_batch = done_mask_batch.bool()
        self.optimizer.zero_grad()
        color = [s.toMove for s in s_batch]
        # only the move that was played is needed from the q network
        q_samples = self.get_played_q_values(sp_batch, color, r_batch)
        with torch.no_grad():
            target_q_values = self.get_q_values(sp_batch, color, "target_network",
                                                sp_inputs)
        loss = self.calc_loss(q_samples, target_q_values,
                r_batch, done_mask_batch)
        loss.backward()
        
        if self.config.grad_clip:
            total_norm = torch.nn.utils.clip_grad_norm_(
                self.q_network.parameters(), self.config.clip_val
            ).item()
        else:
            total_norm = 0
        
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()

        return loss.item(), total_norm


    def save(self):
        torch.save(self.q_network.state_dict(), self.config.model_output)

    def train(self):
        """
        Trains by self-play. Writes to config.output_path:
          config.json   the run's settings
          episodes.csv  one row per training game
          eval.csv      one row per test against the fixed opponents
                        (every config.eval_freq games, 0 to turn off)
        and the older rewards.pkl and losses.pkl.
        """
        rewards = deque(maxlen=self.config.num_episodes)
        losses = deque(maxlen=self.config.num_episodes)

        out = self.config.output_path
        self.save_config(out + "config.json")
        episodes_log = CsvLog(out + "episodes.csv", [
            "episode", "t", "plies", "result", "total_reward", "avg_loss",
            "updates", "epsilon", "seconds"])
        eval_freq = getattr(self.config, "eval_freq", 0)
        eval_log = None
        start_time = time.time()

        t = 0
        episode = 0

        if eval_freq:
            # where the model starts, for comparison
            eval_log = self.run_evaluation(0, t, start_time, eval_log)

        while episode < self.config.num_episodes:
            episode += 1
            total_reward = 0
            total_loss = 0
            updates = 0     # training updates made during this game
            self.env.reset()

            legal_moves = self.env.allLegalMoves(self.env.toMove)
            self.env.makeMove(random.choice(legal_moves))
            legal_moves = self.env.allLegalMoves(self.env.toMove)
            self.env.makeMove(random.choice(legal_moves))

            m = 2
            next_moves = None   # moves and move inputs of the current position,
            next_inputs = None  # carried over from the previous step

            print(f"episode = {episode}, t = {t}")
            
            while m < self.config.max_ep_len:
                m += 1
                t += 1

                if self.env.game_over:
                    break

                # choose action according to current Q and exploration
                if next_moves is None:
                    legal_moves = self.env.allLegalMoves(self.env.toMove)
                    inputs = self.move_inputs(self.env,legal_moves)
                else:
                    legal_moves, inputs = next_moves, next_inputs
                best_move = self.choose_move(legal_moves,inputs)
                move = self.exp_schedule.get_action(best_move)

                # perform action in env
                state = board.Board(self.env)
                reward = self.calculate_reward(move)
                if self.env.toMove == BLACK: # need to negate reward for black
                    reward *= -1.0
                self.env.makeMove(move) # make the move
                done = self.env.game_over
                new_state = board.Board(self.env)
                action = legal_moves.index(move)

                # Inputs for every reply from the new position. choose_move
                # uses them on the next step, and the replay buffer keeps
                # them for the training target (stored as uint8 since every
                # entry is 0 or 1, a quarter of the memory of float32).
                next_moves = self.env.allLegalMoves(self.env.toMove)
                next_inputs = self.move_inputs(self.env,next_moves)

                # store the transition
                self.memory.add(
                    state,
                    new_state,
                    torch.Tensor([action]).long(),
                    torch.Tensor([reward]).float(),
                    torch.Tensor([done]).float(),
                    (next_inputs[0].astype(np.uint8),next_inputs[1]),
                )

                # perform a training step
                if self.is_update_step(t):
                    updates += 1
                loss_eval, grad_eval = self.train_step(
                    t, self.memory, self.config.learning_rate
                )
                total_loss += loss_eval

                # count reward
                total_reward += reward

            # updates to perform at the end of an episode
            rewards.append(total_reward)
            with open(out + "rewards.pkl", "wb") as f:
                pickle.dump(rewards, f)

            # average over the updates made in this game (none early on)
            avg_loss = total_loss / updates if updates else None
            losses.append(avg_loss if updates else float("nan"))
            with open(out + "losses.pkl", "wb") as f:
                pickle.dump(losses, f)

            episodes_log.write({
                "episode": episode, "t": t, "plies": self.env.moveNum,
                "result": game_result_name(self.env),
                "total_reward": total_reward,
                "avg_loss": "" if avg_loss is None else f"{avg_loss:.6g}",
                "updates": updates,
                "epsilon": f"{self.exp_schedule.epsilon:.4f}",
                "seconds": f"{time.time() - start_time:.1f}",
            })

            print(self.env)

            if eval_freq and episode % eval_freq == 0:
                eval_log = self.run_evaluation(episode, t, start_time, eval_log)

        with open(out + "rewards.pkl", "wb") as f:
            pickle.dump(rewards, f)
        print(rewards)

    def save_config(self, path):
        """Writes the run's settings to a JSON file."""
        settings = {k: v for k, v in sorted(vars(self.config).items())
                    if isinstance(v, (int, float, str, bool, list, tuple, type(None)))}
        with open(path, "w") as f:
            json.dump(settings, f, indent=2)

    def is_update_step(self, t):
        """True if train_step makes a training update at step t."""
        return t > self.config.learning_start and t % self.config.learning_freq == 0

    def run_evaluation(self, episode, t, start_time, eval_log):
        """
        Plays the test games against the fixed opponents, prints a summary,
        adds a row to eval.csv and returns its CsvLog.
        """
        opponents = list(getattr(self.config, "eval_opponents", ["random", "greedy1"]))
        start = time.time()
        results = self.evaluate_against(
            opponents,
            getattr(self.config, "eval_games", 10),
            getattr(self.config, "eval_max_plies", 300),
            seed=getattr(self.config, "eval_seed", 0),
        )
        seconds = time.time() - start

        if eval_log is None:
            fields = ["episode", "t", "epsilon", "seconds", "eval_seconds"]
            for name in opponents:
                fields += [f"{name}_wins", f"{name}_draws", f"{name}_losses",
                           f"{name}_score", f"{name}_avg_plies"]
            eval_log = CsvLog(self.config.output_path + "eval.csv", fields)
        row = {"episode": episode, "t": t,
               "epsilon": f"{self.exp_schedule.epsilon:.4f}",
               "seconds": f"{time.time() - start_time:.1f}",
               "eval_seconds": f"{seconds:.1f}"}
        summary = []
        for name in opponents:
            r = results[name]
            row[f"{name}_wins"] = r["wins"]
            row[f"{name}_draws"] = r["draws"]
            row[f"{name}_losses"] = r["losses"]
            row[f"{name}_score"] = f"{r['score']:.3f}"
            row[f"{name}_avg_plies"] = f"{r['avg_plies']:.1f}"
            summary.append(f"{name} {r['wins']}-{r['draws']}-{r['losses']} "
                           f"({100*r['score']:.0f}%)")
        eval_log.write(row)
        print(f"[eval] episode {episode}: " + ", ".join(summary)
              + f"  [{seconds:.0f} s]")
        return eval_log

    def evaluate_against(self, opponents, n_games, max_plies=300, seed=0):
        """
        Plays n_games against each opponent ("random", or "greedyN" for the
        greedy agent looking N moves ahead) with no exploration, the agent
        taking white in even games and black in odd ones. Each game starts
        with 2 random moves; game k uses the same seed at every test, so
        scores at different points of training are comparable. Training's
        random state is left as it was.

        Returns {opponent: {"wins", "draws", "losses", "score", "avg_plies"}}
        from the agent's point of view (score = (wins + draws/2) / games).
        Games reaching max_plies half-moves count as draws.
        """
        saved_random = random.getstate()
        saved_env = self.env
        B = board.Board()
        results = {}
        try:
            self.env = B
            for name in opponents:
                opponent = make_test_opponent(name, B)
                wins = draws = losses = total_plies = 0
                for k in range(n_games):
                    random.seed(seed * 1000003 + k)
                    agent_color = WHITE if k % 2 == 0 else BLACK
                    B.reset()
                    for _ in range(2):
                        B.makeMove(random.choice(B.allLegalMoves()))
                    while not B.game_over and B.moveNum < max_plies:
                        moves = B.allLegalMoves()
                        if B.toMove == agent_color:
                            move = self.choose_move(moves)
                        else:
                            move = opponent.choose_move(moves)
                        B.makeMove(move)
                    total_plies += B.moveNum
                    winner = B.winner if B.game_over else None
                    if winner is None:
                        draws += 1
                    elif winner == agent_color:
                        wins += 1
                    else:
                        losses += 1
                results[name] = {
                    "wins": wins, "draws": draws, "losses": losses,
                    "score": (wins + 0.5*draws) / n_games if n_games else 0.0,
                    "avg_plies": total_plies / n_games if n_games else 0.0,
                }
        finally:
            self.env = saved_env
            random.setstate(saved_random)
        return results

    def train_step(self, t, replay_buffer, lr):
        """
        Perform training step
        """
        loss_eval, grad_eval = 0, 0

        # perform training step
        if self.is_update_step(t):
            loss_eval, grad_eval = self.update_step(t, replay_buffer, lr)
            print(f"loss = {loss_eval}    grad = {grad_eval}")

        # occasionally update target network with q network
        if t % self.config.target_update_freq == 0:
            self.update_target()

        # occasionally save the weights
        if t % self.config.saving_freq == 0:
            self.save()

        return loss_eval, grad_eval




def make_test_opponent(name, B):
    """An opponent for evaluate_against: "random" or "greedyN" (look-ahead N)."""
    if name == "random":
        return RandomAgent(B)
    if name.startswith("greedy"):
        depth = int(name[len("greedy"):] or 1)
        return GreedyAgent(B, depth=depth)
    raise ValueError(f"unknown test opponent {name!r}: use 'random' or 'greedyN'")

def game_result_name(B):
    """How a game ended, for the logs."""
    if not B.game_over:
        return "max length"
    if B.result == board.CHECKMATE:
        return "white mates" if B.winner == WHITE else "black mates"
    return B.result

class CsvLog:
    """Appends rows to a CSV file, writing the header for a new file."""
    def __init__(self, path, fields):
        self.path = path
        self.fields = fields
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    def write(self, row):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)


# from A3 starter code
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def np2torch(x, cast_double_to_float=True):
    """
    Utility function that accepts a numpy array and does the following:
        1. Convert to torch tensor
        2. Move it to the GPU (if CUDA is available)
        3. Optionally casts float64 to float32 (torch is picky about types)
    """
    x = torch.from_numpy(x).to(device)
    if cast_double_to_float and x.dtype is torch.float64:
        x = x.float()
    return x



def main():
    B = board.Board()

    engine = Agent(B,config.config_simpleagent())

    legal_moves = B.allLegalMoves(B.toMove)
    values = engine.evaluate_moves(B,legal_moves,"q_network")
    zipped = zip([B.moveName(m) for m in legal_moves], values)
    for m,v in sorted(zipped, key=lambda x: x[1], reverse=True):
        print(f"eval({m}) = {v}")

    # make some moves first
    #B.makeMove("d2d4")
    #B.makeMove("e7e5")

    #print(B)
    #reward = engine.calculate_reward("d4xe5")
    #print(f"reward(d4xe5) = {reward}")
    
    B.makeMove("e2e4")
    B.makeMove("d7d5")
    #B.makeMove("e4xd5")

    print(B)

    legal_moves = B.allLegalMoves(B.toMove)
    values = engine.evaluate_moves(B,legal_moves,"q_network")
    zipped = zip([B.moveName(m) for m in legal_moves], values)
    for m,v in sorted(zipped, key=lambda x: x[1], reverse=True):
        print(f"eval({m}) = {v}")

if __name__ == "__main__":
    main()

