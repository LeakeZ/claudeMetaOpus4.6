"""
Meta-Training Script for VLC-IPAC Meta-DRL
============================================

Follows RF main.py structure EXACTLY:

  Meta-Episode Loop:
    For each meta-episode:
      For each task (VLC scenario):
        1. Collect experiences in task environment
        2. replay_tra() — inner loop SAC updates (task adaptation)
        3. replay_val() — compute validation losses (no gradient step)
      OPT(accumulated_losses) — outer loop meta-gradient update

  Adaptation Loop (after meta-training):
    For a new unseen VLC scenario:
      1. Collect experiences
      2. replay_test() — standard SAC updates (few-shot adaptation)
      3. Evaluate adapted performance

Usage:
    python main_vlc.py
"""

import os
import numpy as np
import torch as T

# These imports assume vlc_system.py and vlc_environment.py exist
# from the previous conversation's implementation
from vlc_system import VLCSystem
from vlc_environment import VLCEnvironment
from vlc_agent import Agent
from vlc_tasks import VLCTaskGenerator


def collect_task_data(env, agent, num_steps, store_in='train'):
    """
    Collect experiences by running the agent in the environment.
    
    Args:
        env: VLCEnvironment instance
        num_steps: Number of steps to collect
        store_in: 'train' for meta-learning buffer, 'test' for adaptation buffer
    """
    state = env.reset()
    total_reward = 0
    
    for step in range(num_steps):
        action = agent.choose_action(state)
        next_state, reward, done, info = env.step(action)
        
        if store_in == 'train':
            agent.memorize(state, action, reward, next_state)
        else:
            agent.memorize_test(state, action, reward, next_state)
        
        total_reward += reward
        state = next_state
        
        if done:
            state = env.reset()
    
    return total_reward / num_steps, info


def meta_train(num_meta_episodes=200, num_tasks=10, length_task=50,
               inner_updates=5, num_collect_steps=50):
    """
    Meta-training loop following RF main.py structure.
    
    Args:
        num_meta_episodes: Number of outer loop iterations
        num_tasks: Number of VLC tasks per meta-episode
        length_task: Steps per task (buffer region size)
        inner_updates: Number of replay_tra() calls per task
        num_collect_steps: Steps to collect per task before updating
    """
    
    # Task generator
    task_gen = VLCTaskGenerator(seed=42)
    
    # Create a reference task to get dimensions
    ref_config = task_gen.generate_task(task_id=0)
    ref_system = VLCSystem(ref_config)
    ref_env = VLCEnvironment(ref_system)
    
    state_dim = ref_env.state_dim
    action_dim = ref_env.action_dim
    
    print(f"VLC Meta-DRL Training")
    print(f"=" * 60)
    print(f"State dim: {state_dim}, Action dim: {action_dim}")
    print(f"Meta-episodes: {num_meta_episodes}")
    print(f"Tasks per episode: {num_tasks}")
    print(f"Inner updates per task: {inner_updates}")
    print(f"Steps per task: {length_task}")
    print(f"=" * 60)
    
    # Initialize agent
    agent = Agent(
        alpha=3e-4,
        beta=3e-4,
        n_actions=action_dim,
        input_dims=state_dim,
        length_task=length_task,
        num_task=num_tasks,
        batch_size=32,
        gamma=0.99,
        tau=0.005,
        reward_scale=1,
    )
    
    # Tracking
    meta_rewards = []
    best_meta_reward = -np.inf
    
    for meta_ep in range(num_meta_episodes):
        # Generate diverse tasks for this meta-episode
        task_configs = task_gen.generate_task_batch(num_tasks,
                                                    start_id=meta_ep * num_tasks)
        
        validation_losses = []  # Accumulate across tasks
        episode_rewards = []

        # Zero gradients before accumulating across tasks
        agent.zero_meta_grads()
        
        for task_idx, task_config in enumerate(task_configs):
            # Update agent's task pointer
            agent.task_number = task_idx
            agent.episode = meta_ep
            
            # Create task environment
            task_system = VLCSystem(task_config)
            task_env = VLCEnvironment(task_system)
            
            # --- Step 1: Collect task-specific experiences ---
            avg_reward, info = collect_task_data(
                task_env, agent, num_steps=length_task, store_in='train'
            )
            episode_rewards.append(avg_reward)
            
            # --- Step 2: Inner loop — replay_tra() ---
            # Perform several SAC updates on this task's data
            for _ in range(inner_updates):
                agent.replay_tra()
            
            # --- Step 3: Validation — replay_val() ---
            # Compute losses after adaptation (no gradient step)
            val_losses = agent.replay_val()
            validation_losses.append(val_losses)
        
        # --- Step 4: Outer loop — OPT() ---
        # Apply accumulated meta-gradients across all tasks
        agent.OPT(validation_losses)
        
        # Track progress
        mean_reward = np.mean(episode_rewards)
        meta_rewards.append(mean_reward)
        
        if mean_reward > best_meta_reward:
            best_meta_reward = mean_reward
            agent.save_models()
        
        if meta_ep % 10 == 0:
            print(f"Meta-Ep {meta_ep:4d} | "
                  f"Avg Reward: {mean_reward:7.3f} | "
                  f"Best: {best_meta_reward:7.3f} | "
                  f"Tasks: {num_tasks}")
    
    print(f"\nMeta-training complete!")
    print(f"Best meta-reward: {best_meta_reward:.3f}")
    
    return agent, meta_rewards


def adaptation_test(agent, task_gen, num_adaptation_steps=10,
                    num_collect_steps=50, difficulties=None):
    """
    Test few-shot adaptation on new unseen VLC scenarios.
    
    This evaluates the key meta-learning benefit: can the agent
    adapt to a brand new VLC configuration in just a few gradient steps?
    
    Args:
        agent: Meta-trained agent
        task_gen: Task generator for creating test scenarios
        num_adaptation_steps: Number of replay_test() updates
        num_collect_steps: Steps to collect before each update
        difficulties: List of difficulty levels to test
    """
    if difficulties is None:
        difficulties = ['easy', 'medium', 'hard']
    
    print(f"\n{'=' * 60}")
    print(f"Adaptation Test — Few-Shot Performance on New Scenarios")
    print(f"{'=' * 60}")
    
    for difficulty in difficulties:
        test_config = task_gen.generate_adaptation_task(difficulty)
        test_system = VLCSystem(test_config)
        test_env = VLCEnvironment(test_system)
        
        # Evaluate BEFORE adaptation (zero-shot)
        pre_rewards = []
        state = test_env.reset()
        for step in range(num_collect_steps):
            action = agent.choose_action(state)
            next_state, reward, done, info = test_env.step(action)
            pre_rewards.append(reward)
            state = next_state
            if done:
                state = test_env.reset()
        
        pre_reward = np.mean(pre_rewards)
        pre_rate = info.get('sum_rate', 0)
        pre_error = info.get('avg_pos_error', 0)
        
        # Adaptation — collect data and do replay_test() updates
        for adapt_step in range(num_adaptation_steps):
            # Collect experiences
            state = test_env.reset()
            for step in range(num_collect_steps):
                action = agent.choose_action(state)
                next_state, reward, done, info = test_env.step(action)
                agent.memorize_test(state, action, reward, next_state)
                state = next_state
                if done:
                    state = test_env.reset()
            
            # One SAC update step
            agent.replay_test()
        
        # Evaluate AFTER adaptation
        post_rewards = []
        state = test_env.reset()
        for step in range(num_collect_steps):
            action = agent.choose_action(state)
            next_state, reward, done, info = test_env.step(action)
            post_rewards.append(reward)
            state = next_state
            if done:
                state = test_env.reset()
        
        post_reward = np.mean(post_rewards)
        post_rate = info.get('sum_rate', 0)
        post_error = info.get('avg_pos_error', 0)
        
        improvement = post_reward - pre_reward
        
        print(f"\n  [{difficulty.upper()}] Room: "
              f"{test_config['room_length']:.0f}x{test_config['room_width']:.0f}x"
              f"{test_config['room_height']:.1f}m")
        print(f"    Before adaptation: reward={pre_reward:.3f}, "
              f"rate={pre_rate:.1f} Mbps, error={pre_error*100:.1f} cm")
        print(f"    After {num_adaptation_steps} steps: reward={post_reward:.3f}, "
              f"rate={post_rate:.1f} Mbps, error={post_error*100:.1f} cm")
        print(f"    Improvement: {improvement:+.3f}")
    
    print(f"\n{'=' * 60}")


if __name__ == "__main__":
    # Ensure checkpoint directory exists
    os.makedirs('tmp/vlc_sac', exist_ok=True)
    
    # Handle OpenMP issue on some systems
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    
    # Meta-training
    agent, rewards = meta_train(
        num_meta_episodes=200,
        num_tasks=10,
        length_task=50,
        inner_updates=5,
        num_collect_steps=50,
    )
    
    # Test adaptation on new scenarios
    task_gen = VLCTaskGenerator(seed=999)
    adaptation_test(agent, task_gen, num_adaptation_steps=10)
