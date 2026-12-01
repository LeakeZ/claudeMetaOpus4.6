"""
SAC Agent with Meta-Learning for VLC-IPAC
==========================================

Follows RF sac_torch.py Agent class EXACTLY:
  - replay_tra(): Inner loop — standard SAC update for task-specific adaptation
  - replay_val(): Validation — compute losses WITHOUT applying gradients
  - OPT(): Outer loop — apply accumulated meta-losses
  - replay_test(): Standard SAC update for adaptation/testing

The meta-learning structure:
  1. For each task: replay_tra() applies inner-loop SAC updates
  2. After inner loop: replay_val() computes validation losses
  3. After all tasks: OPT() applies accumulated meta-gradients

This is the MAML pattern: learn an initialization that enables fast
adaptation via a few gradient steps on any new task.
"""

import os
import torch as T
import torch.nn.functional as F
import numpy as np

from vlc_buffer import ReplayBuffer
from vlc_networks import ActorNetwork, CriticNetwork, ValueNetwork


class Agent:
    """
    SAC Agent with MAML meta-learning for VLC-IPAC.
    
    Interface matches RF Agent exactly:
      - choose_action(observation) -> action
      - memorize(state, action, reward, new_state)
      - replay_tra() -> inner loop SAC update
      - replay_val() -> validation losses (no gradient step)
      - OPT(losses) -> meta-gradient update
      - replay_test() -> standard SAC update (adaptation)
    """
    
    def __init__(self, alpha=3e-4, beta=3e-4, n_actions=22, input_dims=133,
                 length_task=50, task_number=0, num_task=10, episode=0,
                 tau=0.005, batch_size=32, reward_scale=1, gamma=0.99):
        
        self.gamma = gamma
        self.tau = tau
        self.length_task = length_task
        self.task_number = task_number
        self.num_task = num_task
        self.episode = episode
        self.pointer = 0
        self.max_size = 100000
        self.batch_size = batch_size
        self.n_actions = n_actions
        self.scale = reward_scale
        
        # Training buffer (meta-learning)
        self.memory = ReplayBuffer(self.max_size, input_dims, n_actions)
        # Test buffer (adaptation)
        self.memory_test = ReplayBuffer(self.max_size, input_dims, n_actions)
        
        # Networks — same architecture as RF, dimensions adapted for VLC
        # max_action=1 because tanh output is scaled in environment
        self.actor = ActorNetwork(alpha, input_dims, max_action=1,
                                  n_actions=n_actions, name='actor')
        self.critic_1 = CriticNetwork(beta, input_dims, n_actions,
                                      name='critic_1')
        self.critic_2 = CriticNetwork(beta, input_dims, n_actions,
                                      name='critic_2')
        self.value = ValueNetwork(beta, input_dims, name='value')
        self.target_value = ValueNetwork(beta, input_dims, name='target_value')
        
        # Initialize target = value (hard copy)
        self.update_network_parameters(tau=1)
    
    def choose_action(self, observation):
        """Select action from current policy. Matches RF interface."""
        state = T.as_tensor(np.asarray(observation, dtype=np.float32)[None]).to(self.actor.device)
        actions, _ = self.actor.sample_normal(state, reparameterize=False)
        return actions.cpu().detach().numpy()[0]
    
    def memorize(self, state, action, reward, new_state):
        """Store transition in training buffer."""
        self.memory.store_transition(state, action, reward, new_state)
    
    def memorize_test(self, state, action, reward, new_state):
        """Store transition in test/adaptation buffer."""
        self.memory_test.store_transition(state, action, reward, new_state)
    
    def update_network_parameters(self, tau=None):
        """Soft update target value network. Matches RF exactly."""
        if tau is None:
            tau = self.tau
        
        target_value_params = self.target_value.named_parameters()
        value_params = self.value.named_parameters()
        
        target_value_state_dict = dict(target_value_params)
        value_state_dict = dict(value_params)
        
        for name in value_state_dict:
            value_state_dict[name] = tau * value_state_dict[name].clone() + \
                    (1 - tau) * target_value_state_dict[name].clone()
        
        self.target_value.load_state_dict(value_state_dict)
    
    def replay_tra(self):
        """
        Inner loop: Standard SAC update on task-specific data.
        
        This is called during the inner loop of meta-learning.
        It performs a standard SAC update using experiences from the
        CURRENT task (indexed by task_number and episode).
        
        Follows RF replay_tra() exactly:
          1. Sample from task-specific buffer region
          2. Compute value, critic, actor losses
          3. Apply gradients (inner loop adaptation)
          4. Soft-update target value network
        """
        # Sample from task-specific region of buffer
        state, action, reward, new_state = \
            self.memory.sample_buffer(self.batch_size, self.length_task,
                                      self.task_number, self.num_task,
                                      self.episode)
        
        reward = T.tensor(reward, dtype=T.float).to(self.actor.device)
        state_ = T.tensor(new_state, dtype=T.float).to(self.actor.device)
        state = T.tensor(state, dtype=T.float).to(self.actor.device)
        action = T.tensor(action, dtype=T.float).to(self.actor.device)
        
        # --- Value Network Update ---
        # V(s) should approximate E[Q(s,a) - alpha * log pi(a|s)]
        value = self.value(state).view(-1)
        value_ = self.target_value(state_).view(-1)
        
        actions, log_probs = self.actor.sample_normal(state, reparameterize=False)
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = T.min(q1_new_policy, q2_new_policy).view(-1)
        
        value_target = critic_value - log_probs
        value_loss = 0.5 * F.mse_loss(value, value_target)
        
        self.value.optimizer.zero_grad()
        value_loss.backward(retain_graph=True)
        self.value.optimizer.step()
        
        # --- Actor Network Update ---
        # Maximize Q(s, a_new) - alpha * log pi(a_new|s)
        actions, log_probs = self.actor.sample_normal(state, reparameterize=True)
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = T.min(q1_new_policy, q2_new_policy).view(-1)
        
        actor_loss = (log_probs - critic_value).mean()
        
        self.actor.optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)
        self.actor.optimizer.step()
        
        # --- Critic Networks Update ---
        # Q(s,a) should approximate r + gamma * V(s')
        q_hat = self.scale * reward + self.gamma * value_
        q1_old_policy = self.critic_1.forward(state, action).view(-1)
        q2_old_policy = self.critic_2.forward(state, action).view(-1)
        critic_1_loss = 0.5 * F.mse_loss(q1_old_policy, q_hat)
        critic_2_loss = 0.5 * F.mse_loss(q2_old_policy, q_hat)
        critic_loss = critic_1_loss + critic_2_loss
        
        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()
        critic_loss.backward()
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()
        
        # Soft update target
        self.update_network_parameters()
    
    def zero_meta_grads(self):
        """Zero all gradients before a new meta-episode's validation phase."""
        self.value.optimizer.zero_grad()
        self.actor.optimizer.zero_grad()
        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()

    def replay_val(self):
        """
        Validation: Compute SAC losses and immediately accumulate gradients.

        Uses First-Order MAML (FOMAML) approach: after inner loop adaptation
        via replay_tra(), we compute validation losses on the adapted parameters
        and immediately backpropagate to accumulate gradients. This avoids the
        need to backpropagate through the inner loop optimizer steps (which
        would require higher-order gradients and causes in-place modification
        errors in PyTorch).

        FOMAML is theoretically justified and performs comparably to full MAML
        in practice (Nichol et al., 2018).

        Gradients accumulate across tasks (no zero_grad here). OPT() averages
        and steps all optimizers after all tasks are processed.

        Returns:
            (value_loss, actor_loss, critic_loss) as float scalars for logging
        """
        # Sample from task-specific region (same indexing as replay_tra)
        state, action, reward, new_state = \
            self.memory.sample_buffer(self.batch_size, self.length_task,
                                      self.task_number, self.num_task,
                                      self.episode)

        reward = T.tensor(reward, dtype=T.float).to(self.actor.device)
        state_ = T.tensor(new_state, dtype=T.float).to(self.actor.device)
        state = T.tensor(state, dtype=T.float).to(self.actor.device)
        action = T.tensor(action, dtype=T.float).to(self.actor.device)

        # --- Value loss ---
        value = self.value(state).view(-1)
        value_ = self.target_value(state_).view(-1)

        actions, log_probs = self.actor.sample_normal(state, reparameterize=False)
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = T.min(q1_new_policy, q2_new_policy).view(-1)

        value_target = critic_value - log_probs
        value_loss = 0.5 * F.mse_loss(value, value_target)

        # --- Actor loss ---
        actions, log_probs = self.actor.sample_normal(state, reparameterize=True)
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = T.min(q1_new_policy, q2_new_policy).view(-1)

        actor_loss = (log_probs - critic_value).mean()

        # --- Critic loss ---
        q_hat = self.scale * reward + self.gamma * value_
        q1_old_policy = self.critic_1.forward(state, action).view(-1)
        q2_old_policy = self.critic_2.forward(state, action).view(-1)
        critic_1_loss = 0.5 * F.mse_loss(q1_old_policy, q_hat)
        critic_2_loss = 0.5 * F.mse_loss(q2_old_policy, q_hat)
        critic_loss = critic_1_loss + critic_2_loss

        # FOMAML: immediately backprop to accumulate gradients
        # (no zero_grad — gradients accumulate across tasks)
        total_loss = value_loss + actor_loss + critic_loss
        total_loss.backward()

        # Return scalar values for logging only
        return value_loss.item(), actor_loss.item(), critic_loss.item()

    def OPT(self, losses):
        """
        Outer loop: Apply accumulated meta-gradients (FOMAML).

        Gradients have already been accumulated across all tasks by
        replay_val() calls. This method averages the gradients by the
        number of tasks, steps all optimizers, zeros gradients for the
        next meta-episode, and soft-updates the target network.

        Args:
            losses: list of (value_loss, actor_loss, critic_loss) tuples
                    (scalar values for logging only)
        """
        n_tasks = max(len(losses), 1)

        # Scale accumulated gradients by 1/n_tasks to get the average
        for net in [self.value, self.actor, self.critic_1, self.critic_2]:
            for p in net.parameters():
                if p.grad is not None:
                    p.grad.div_(n_tasks)

        # Step all optimizers
        self.value.optimizer.step()
        self.actor.optimizer.step()
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()

        # Zero gradients for next meta-episode
        self.value.optimizer.zero_grad()
        self.actor.optimizer.zero_grad()
        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()

        # Soft update target
        self.update_network_parameters()
    
    def replay_test(self):
        """
        Standard SAC update for adaptation/testing.
        
        Used during the adaptation phase when evaluating on a new task.
        Samples from the test buffer (not task-indexed) and performs
        a standard SAC update. This is the same as replay_tra but
        uses the test buffer with random sampling.
        
        Follows RF replay_test() exactly.
        """
        # Sample randomly from test buffer
        state, action, reward, new_state = \
            self.memory_test.sample_buffer_test(self.batch_size)
        
        reward = T.tensor(reward, dtype=T.float).to(self.actor.device)
        state_ = T.tensor(new_state, dtype=T.float).to(self.actor.device)
        state = T.tensor(state, dtype=T.float).to(self.actor.device)
        action = T.tensor(action, dtype=T.float).to(self.actor.device)
        
        # --- Value Network Update ---
        value = self.value(state).view(-1)
        value_ = self.target_value(state_).view(-1)
        
        actions, log_probs = self.actor.sample_normal(state, reparameterize=False)
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = T.min(q1_new_policy, q2_new_policy).view(-1)
        
        value_target = critic_value - log_probs
        value_loss = 0.5 * F.mse_loss(value, value_target)
        
        self.value.optimizer.zero_grad()
        value_loss.backward(retain_graph=True)
        self.value.optimizer.step()
        
        # --- Actor Network Update ---
        actions, log_probs = self.actor.sample_normal(state, reparameterize=True)
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = T.min(q1_new_policy, q2_new_policy).view(-1)
        
        actor_loss = (log_probs - critic_value).mean()
        
        self.actor.optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)
        self.actor.optimizer.step()
        
        # --- Critic Networks Update ---
        q_hat = self.scale * reward + self.gamma * value_
        q1_old_policy = self.critic_1.forward(state, action).view(-1)
        q2_old_policy = self.critic_2.forward(state, action).view(-1)
        critic_1_loss = 0.5 * F.mse_loss(q1_old_policy, q_hat)
        critic_2_loss = 0.5 * F.mse_loss(q2_old_policy, q_hat)
        critic_loss = critic_1_loss + critic_2_loss
        
        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()
        critic_loss.backward()
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()
        
        # Soft update target
        self.update_network_parameters()
    
    def save_models(self):
        """Save all network checkpoints."""
        print('.... saving models ....')
        os.makedirs(self.actor.checkpoint_dir, exist_ok=True)
        T.save(self.actor.state_dict(), self.actor.checkpoint_file)
        T.save(self.value.state_dict(), self.value.checkpoint_file)
        T.save(self.target_value.state_dict(), self.target_value.checkpoint_file)
        T.save(self.critic_1.state_dict(), self.critic_1.checkpoint_file)
        T.save(self.critic_2.state_dict(), self.critic_2.checkpoint_file)
    
    def load_models(self):
        """Load all network checkpoints."""
        print('.... loading models ....')
        self.actor.load_state_dict(T.load(self.actor.checkpoint_file))
        self.value.load_state_dict(T.load(self.value.checkpoint_file))
        self.target_value.load_state_dict(T.load(self.target_value.checkpoint_file))
        self.critic_1.load_state_dict(T.load(self.critic_1.checkpoint_file))
        self.critic_2.load_state_dict(T.load(self.critic_2.checkpoint_file))
