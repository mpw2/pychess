from collections import namedtuple
import random
import torch

# next_move_inputs (optional): (states, rewards) network inputs for every
# move from next_state, as built by Agent.move_inputs, so training updates
# don't have to replay those moves again.
transition = namedtuple("transition","state, next_state, action, reward, is_terminal, next_move_inputs",
                        defaults=(None,))

class ReplayBuffer:
    # From MinAtar
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.location = 0
        self.buffer = []

    def add(self, *args):
        # Append when the buffer is not full but overwrite when the buffer is full
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(transition(*args))
        else:
            self.buffer[self.location] = transition(*args)

        # Increment the buffer location
        self.location = (self.location + 1) % self.buffer_size

    def sample(self, batch_size):
        samples = random.sample(self.buffer, batch_size)
        batch_samples = transition(*zip(*samples))
        states = [*batch_samples.state]
        next_states = [*batch_samples.next_state]
        actions = torch.cat(batch_samples.action)
        rewards = torch.cat(batch_samples.reward).flatten()
        dones = torch.cat(batch_samples.is_terminal).flatten()
        next_move_inputs = [*batch_samples.next_move_inputs]

        return states, next_states, actions, rewards, dones, next_move_inputs
