"""
Task-Indexed Replay Buffer for Meta-Learning
=============================================

Follows RF implementation pattern exactly:
  - Task-indexed sampling: t = task_number * length_task + (episode * num_task * length_task)
  - Separate train and test buffers
  - Fixed-size circular buffer

The key indexing allows sampling experiences from specific tasks during
the inner loop (replay_tra) and validation (replay_val) of meta-learning.
"""

import numpy as np
import random


class ReplayBuffer:
    """
    Replay buffer with task-indexed sampling for meta-learning.
    
    Follows RF buffer.py exactly with the task-specific sampling pattern.
    """
    
    def __init__(self, max_size, input_shape, n_actions):
        self.mem_size = max_size
        self.mem_cntr = 0
        self.state_memory = np.zeros((self.mem_size, input_shape), dtype=np.float32)
        self.new_state_memory = np.zeros((self.mem_size, input_shape), dtype=np.float32)
        self.action_memory = np.zeros((self.mem_size, n_actions), dtype=np.float32)
        self.reward_memory = np.zeros(self.mem_size, dtype=np.float32)
    
    def store_transition(self, state, action, reward, state_):
        """Store a single transition."""
        index = self.mem_cntr % self.mem_size
        self.state_memory[index] = state
        self.new_state_memory[index] = state_
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.mem_cntr += 1
    
    def sample_buffer(self, batch_size, length_task, task_number, num_task, episode):
        """
        Sample from specific task region of buffer.
        
        Following RF pattern EXACTLY:
          t = task_number * length_task + (episode * (num_task * length_task))
          sample indices from [t, t + length_task]
        
        This ensures each meta-learning task samples from its own
        experience region in the buffer.
        """
        batch = []
        t = task_number * length_task + (episode * (num_task * length_task))
        
        for i in range(batch_size):
            # Sample within task boundary, with bounds checking
            max_idx = min(t + length_task, self.mem_cntr - 1, self.mem_size - 1)
            min_idx = max(t, 0)
            if max_idx <= min_idx:
                n = min_idx
            else:
                n = random.randint(min_idx, max_idx)
            batch.append(n)
        
        states = self.state_memory[batch]
        states_ = self.new_state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        
        return states, actions, rewards, states_
    
    def sample_buffer_test(self, batch_size):
        """Sample randomly from entire buffer (for adaptation/testing)."""
        max_mem = min(self.mem_cntr, self.mem_size)
        if max_mem == 0:
            max_mem = 1
        batch = np.random.choice(max_mem, batch_size, replace=True)
        
        states = self.state_memory[batch]
        states_ = self.new_state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        
        return states, actions, rewards, states_
