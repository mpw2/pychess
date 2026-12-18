import torch.nn as nn

from constants import *

class config_simpleagent_v2:
    def __init__(self,train_iter=None):
        self.env_name = "SimpleAgent_v2"
        self.training_iteration = 11
        self.record = False
        self.output_path = "results/{}-{}/".format(
            self.env_name, self.training_iteration
        )
        self.model_output = self.output_path + "model.weights"
        self.log_path = self.output_path + "log.txt"
        self.scores_output = self.output_path + "scores.npy"
        self.plot_output = self.output_path + "scores.png"
        self.record_path = self.output_path
        self.record_freq = 5
        self.summary_freq = 1

        #self.load_path = "results/SimpleAgent_v2-10/model.weights"
        #if not train_iter is None:
        #    self.load_path = "results/SimpleAgent_v2-{}/model.weights".format(
        #        train_iter
        #    )
        #    self.training_iteration = train_iter + 1
        
        # model and training config
        self.saving_freq = 1000
        self.num_episodes = 500 # number of episodes
        self.batch_size = 32 # number of moves in a batch
        self.buffer_size = 1000 # number of moves in the replay buffer
        self.target_update_freq = 1000
        self.max_ep_len = 200 # maximum episode length
        self.learning_rate = 0.001
        self.gamma = 0.99 # the discount factor
        self.learning_freq = 10
        self.learning_start = 200

        self.sub_steps = 1

        self.grad_clip = True
        self.clip_val = 100

        self.eps_begin = 0.05
        self.eps_end = 0.01
        self.eps_nsteps = 10000

        # choose moves by looking at the opponent's best reply (slower)
        self.two_ply_search = True
        
        # parameters for the value function model
        self.n_layers = 2
        self.layers_size = [64*NUM_PIECES, 64]

        # hyperparameters

class config_simpleagent:
    def __init__(self,train_iter=None):
        self.env_name = "SimpleAgent_v3"
        self.training_iteration = 14
        self.record = False
        self.output_path = "results/{}-{}/".format(
            self.env_name, self.training_iteration
        )
        self.model_output = self.output_path + "model.weights"
        self.log_path = self.output_path + "log.txt"
        self.scores_output = self.output_path + "scores.npy"
        self.plot_output = self.output_path + "scores.png"
        self.record_path = self.output_path
        self.record_freq = 5
        self.summary_freq = 1

        self.load_path = "results/SimpleAgent_v3-13/model.weights"
        if not train_iter is None:
            self.load_path = "results/SimpleAgent_v3-{}/model.weights".format(
                train_iter
            )
            self.training_iteration = train_iter + 1
        
        # model and training config
        self.saving_freq = 1000
        self.num_episodes = 1000 # number of episodes
        self.batch_size = 32 # number of moves in a batch
        self.buffer_size = 1000 # number of moves in the replay buffer
        self.target_update_freq = 1000
        self.max_ep_len = 200 # maximum episode length
        self.learning_rate = 0.001
        self.gamma = 0.99 # the discount factor
        self.learning_freq = 10
        self.learning_start = 200

        self.sub_steps = 1

        self.grad_clip = True
        self.clip_val = 100

        self.eps_begin = 0.05
        self.eps_end = 0.01
        self.eps_nsteps = 10000

        # choose moves by looking at the opponent's best reply (slower)
        self.two_ply_search = True

        # Test games against fixed opponents during training, written to
        # eval.csv: every eval_freq games (0 = never), eval_games per
        # opponent with alternating colours and no exploration. Opponents
        # are "random" and "greedyN" (greedy agent looking N moves ahead).
        self.eval_freq = 100
        self.eval_games = 10
        self.eval_opponents = ["random", "greedy1", "greedy2", "greedy3"]
        self.eval_max_plies = 300   # longer games count as draws
        self.eval_seed = 0
        
        # parameters for the value function model
        self.n_layers = 1
        self.layers_size = [64]

        # hyperparameters

def get_config(env_name):
    if env_name == "simpleagent":
        return config_simpleagent()

