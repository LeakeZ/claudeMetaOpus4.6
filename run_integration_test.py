"""
Integration Test for VLC-STAR-RIS Meta-DRL System
==================================================

Runs a shortened but complete meta-training pipeline and collects
all data needed for publication-quality plots. Tests:

1. VLC physics engine (channel gains, noise, rates, positioning, illumination)
2. RL environment (state/action dims, reward signal, episode flow)
3. SAC agent (forward pass, replay_tra, replay_val, OPT, replay_test)
4. Meta-training loop (convergence over meta-episodes)
5. Adaptation test (zero-shot vs few-shot on easy/medium/hard)
6. Baseline comparisons (random, no-RIS, fixed-RIS)
7. Pareto frontier (alpha sweep for rate-positioning tradeoff)
8. Illumination heatmap data
9. CDF data for positioning errors

All collected data is saved to results/ as .npz files for plotting.

Usage:
    python run_integration_test.py
"""

import os
import sys
import json
import time
import numpy as np
import torch as T

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vlc_system import VLCSystem
from vlc_environment import VLCEnvironment
from vlc_agent import Agent
from vlc_tasks import VLCTaskGenerator


def ensure_dirs():
    os.makedirs('results', exist_ok=True)
    os.makedirs('tmp/vlc_sac', exist_ok=True)


# =============================================================================
# Test 1: VLC Physics Validation
# =============================================================================
def test_physics():
    """Validate VLC physics engine across different task configurations."""
    print("\n" + "=" * 70)
    print("TEST 1: VLC Physics Validation")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=42)
    results = {
        'difficulties': [],
        'direct_gains': [],
        'ris_t_gains': [],
        'ris_r_gains': [],
        'led_ris_gains': [],
        'rates': [],
        'sum_rates': [],
        'snr_db': [],
        'pos_errors': [],
        'min_illum': [],
        'avg_illum': [],
    }

    for diff in ['easy', 'medium', 'hard']:
        config = tg.generate_adaptation_task(diff)
        sys_model = VLCSystem(config)
        user_pos = sys_model.generate_user_positions(seed=0)
        H_direct, H_LS, H_SU_t, H_SU_r = sys_model.generate_channel_matrices(user_pos)

        # Full power allocation
        p = np.ones(sys_model.num_leds) * config['P_led_max']
        theta_t = np.ones(sys_model.num_ris_elements) * 0.7
        theta_r = np.ones(sys_model.num_ris_elements) * 0.3

        H_total = sys_model.compute_total_channel(H_direct, H_LS, H_SU_t, H_SU_r, theta_t, theta_r)
        snr, rates, P_rx = sys_model.compute_snr_and_rate(H_total, p)
        pos_err, _ = sys_model.compute_positioning_error(user_pos, H_total, p)
        min_i, avg_i, max_i = sys_model.compute_illumination(p, grid_points=10)

        results['difficulties'].append(diff)
        results['direct_gains'].append(H_direct.flatten().tolist())
        results['ris_t_gains'].append(H_SU_t.flatten().tolist())
        results['ris_r_gains'].append(H_SU_r.flatten().tolist())
        results['led_ris_gains'].append(H_LS.flatten().tolist())
        results['rates'].append(rates.tolist())
        results['sum_rates'].append(float(np.sum(rates)))
        results['snr_db'].append((10 * np.log10(np.maximum(snr, 1e-10))).tolist())
        results['pos_errors'].append(pos_err.tolist())
        results['min_illum'].append(float(min_i))
        results['avg_illum'].append(float(avg_i))

        print(f"\n  [{diff.upper()}] Room: {config['room_length']:.0f}x{config['room_width']:.0f}x{config['room_height']:.1f}m")
        print(f"    H_direct: [{H_direct.min():.2e}, {H_direct.max():.2e}]")
        print(f"    H_SU_t:   [{H_SU_t.min():.2e}, {H_SU_t.max():.2e}]")
        print(f"    H_LS:     [{H_LS.min():.2e}, {H_LS.max():.2e}]")
        print(f"    Rates:    {rates} Mbps (sum={np.sum(rates):.1f})")
        print(f"    SNR:      {10*np.log10(np.maximum(snr,1e-10))} dB")
        print(f"    Pos err:  {pos_err*100} cm")
        print(f"    Illum:    min={min_i:.0f}, avg={avg_i:.0f} lux")

    np.savez('results/physics_validation.npz', **{k: np.array(v) if isinstance(v, list) else v for k, v in results.items()})
    print("\n  [OK] Physics data saved to results/physics_validation.npz")
    return True


# =============================================================================
# Test 2: RL Environment Validation
# =============================================================================
def test_environment():
    """Validate RL environment state/action dims, reward signal."""
    print("\n" + "=" * 70)
    print("TEST 2: RL Environment Validation")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=42)
    config = tg.generate_adaptation_task('medium')
    sys_model = VLCSystem(config)
    env = VLCEnvironment(sys_model)

    print(f"  State dim: {env.state_dim}")
    print(f"  Action dim: {env.action_dim}")

    state = env.reset()
    assert state.shape == (env.state_dim,), f"State shape mismatch: {state.shape}"
    assert not np.any(np.isnan(state)), "NaN in initial state"

    # Random action episode
    rewards = []
    for _ in range(50):
        action = np.random.uniform(-1, 1, env.action_dim)
        next_state, reward, done, info = env.step(action)
        rewards.append(reward)
        assert next_state.shape == (env.state_dim,), f"Next state shape: {next_state.shape}"
        assert not np.isnan(reward), "NaN reward"

    print(f"  Random agent: mean_reward={np.mean(rewards):.3f}, "
          f"sum_rate={info['sum_rate']:.1f} Mbps")

    # Good deliberate action
    good_action = np.ones(env.action_dim) * 0.8  # High power, balanced RIS
    state = env.reset()
    _, reward_good, _, info_good = env.step(good_action)
    print(f"  Good action: reward={reward_good:.3f}, "
          f"sum_rate={info_good['sum_rate']:.1f} Mbps")
    print(f"  [OK] Environment validated")
    return True


# =============================================================================
# Test 3: Agent Forward Pass and Learning
# =============================================================================
def test_agent():
    """Validate SAC agent: forward pass, memory, replay methods."""
    print("\n" + "=" * 70)
    print("TEST 3: Agent Forward Pass & Learning")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=42)
    config = tg.generate_adaptation_task('medium')
    sys_model = VLCSystem(config)
    env = VLCEnvironment(sys_model)

    agent = Agent(
        alpha=3e-4, beta=3e-4,
        n_actions=env.action_dim,
        input_dims=env.state_dim,
        length_task=50, num_task=5,
        batch_size=32, gamma=0.99,
        tau=0.005, reward_scale=1,
    )

    # Collect experiences
    state = env.reset()
    for step in range(60):
        action = agent.choose_action(state)
        next_state, reward, done, info = env.step(action)
        agent.memorize(state, action, reward, next_state)
        state = next_state
        if done:
            state = env.reset()

    print(f"  Buffer filled: {agent.memory.mem_cntr} transitions")

    # Test replay_tra
    agent.task_number = 0
    agent.episode = 0
    agent.replay_tra()
    print(f"  replay_tra() executed successfully")

    # Test replay_val
    val_losses = agent.replay_val()
    print(f"  replay_val() returned {len(val_losses)} losses: "
          f"v={float(val_losses[0]):.4f}, a={float(val_losses[1]):.4f}, c={float(val_losses[2]):.4f}")

    # Test OPT
    agent.OPT([val_losses])
    print(f"  OPT() executed successfully")

    # Test replay_test
    for step in range(40):
        action = agent.choose_action(state)
        next_state, reward, done, info = env.step(action)
        agent.memorize_test(state, action, reward, next_state)
        state = next_state
        if done:
            state = env.reset()
    agent.replay_test()
    print(f"  replay_test() executed successfully")

    # Test save/load
    agent.save_models()
    agent.load_models()
    print(f"  save/load models executed successfully")
    print(f"  [OK] Agent validated")
    return True


# =============================================================================
# Test 4: Meta-Training Loop (Shortened)
# =============================================================================
def run_meta_training(num_meta_episodes=40, num_tasks=5, length_task=50,
                      inner_updates=3, num_collect_steps=50):
    """Run shortened meta-training and collect convergence data."""
    print("\n" + "=" * 70)
    print("TEST 4: Meta-Training Convergence")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=42)
    ref_config = tg.generate_task(task_id=0)
    ref_system = VLCSystem(ref_config)
    ref_env = VLCEnvironment(ref_system)

    state_dim = ref_env.state_dim
    action_dim = ref_env.action_dim

    agent = Agent(
        alpha=3e-4, beta=3e-4,
        n_actions=action_dim, input_dims=state_dim,
        length_task=length_task, num_task=num_tasks,
        batch_size=32, gamma=0.99,
        tau=0.005, reward_scale=1,
    )

    # Tracking arrays
    meta_rewards = []
    meta_sum_rates = []
    meta_pos_errors = []
    meta_illum = []
    best_reward = -np.inf

    print(f"  Config: {num_meta_episodes} meta-eps, {num_tasks} tasks/ep, "
          f"{inner_updates} inner updates")
    print(f"  State dim: {state_dim}, Action dim: {action_dim}")

    t_start = time.time()

    for meta_ep in range(num_meta_episodes):
        task_configs = tg.generate_task_batch(num_tasks, start_id=meta_ep * num_tasks)
        validation_losses = []
        ep_rewards = []
        ep_rates = []
        ep_pos_errors = []
        ep_illum = []

        # Zero gradients before accumulating across tasks (FOMAML)
        agent.zero_meta_grads()

        for task_idx, task_config in enumerate(task_configs):
            agent.task_number = task_idx
            agent.episode = meta_ep

            task_system = VLCSystem(task_config)
            task_env = VLCEnvironment(task_system)

            # Collect task data
            state = task_env.reset()
            task_reward = 0
            last_info = {}
            for step in range(num_collect_steps):
                action = agent.choose_action(state)
                next_state, reward, done, info = task_env.step(action)
                agent.memorize(state, action, reward, next_state)
                task_reward += reward
                last_info = info
                state = next_state
                if done:
                    state = task_env.reset()

            ep_rewards.append(task_reward / num_collect_steps)
            ep_rates.append(last_info.get('sum_rate', 0))
            ep_pos_errors.append(last_info.get('avg_pos_error', 0))
            ep_illum.append(last_info.get('min_illumination', 0))

            # Inner loop
            for _ in range(inner_updates):
                agent.replay_tra()

            # Validation
            val_losses = agent.replay_val()
            validation_losses.append(val_losses)

        # Outer loop
        agent.OPT(validation_losses)

        mean_reward = np.mean(ep_rewards)
        meta_rewards.append(mean_reward)
        meta_sum_rates.append(np.mean(ep_rates))
        meta_pos_errors.append(np.mean(ep_pos_errors))
        meta_illum.append(np.mean(ep_illum))

        if mean_reward > best_reward:
            best_reward = mean_reward
            agent.save_models()

        if meta_ep % 5 == 0 or meta_ep == num_meta_episodes - 1:
            elapsed = time.time() - t_start
            print(f"  Meta-Ep {meta_ep:3d}/{num_meta_episodes} | "
                  f"Reward: {mean_reward:7.3f} | "
                  f"Rate: {np.mean(ep_rates):6.1f} Mbps | "
                  f"Pos: {np.mean(ep_pos_errors)*100:5.1f} cm | "
                  f"Best: {best_reward:7.3f} | "
                  f"Time: {elapsed:.0f}s")

    # Save convergence data
    np.savez('results/meta_training.npz',
             meta_rewards=np.array(meta_rewards),
             meta_sum_rates=np.array(meta_sum_rates),
             meta_pos_errors=np.array(meta_pos_errors),
             meta_illum=np.array(meta_illum),
             num_meta_episodes=num_meta_episodes,
             num_tasks=num_tasks)

    print(f"\n  [OK] Meta-training data saved. Best reward: {best_reward:.3f}")
    return agent, tg


# =============================================================================
# Test 5: Adaptation Test (Zero-Shot vs Few-Shot)
# =============================================================================
def run_adaptation_test(agent, num_adaptation_steps=15, num_eval_steps=100):
    """Test adaptation on easy/medium/hard with detailed tracking."""
    print("\n" + "=" * 70)
    print("TEST 5: Adaptation Performance (Zero-Shot vs Few-Shot)")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=999)
    results = {
        'difficulties': ['easy', 'medium', 'hard'],
        'zero_shot_rewards': [],
        'zero_shot_rates': [],
        'zero_shot_pos_errors': [],
        'adapted_rewards': [],
        'adapted_rates': [],
        'adapted_pos_errors': [],
        'adaptation_curves': [],  # reward at each adaptation step
    }

    for diff in results['difficulties']:
        config = tg.generate_adaptation_task(diff)
        sys_model = VLCSystem(config)
        env = VLCEnvironment(sys_model)

        # Zero-shot evaluation
        state = env.reset()
        zs_rewards, zs_rates, zs_errors = [], [], []
        for step in range(num_eval_steps):
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            zs_rewards.append(reward)
            zs_rates.append(info['sum_rate'])
            zs_errors.append(info['avg_pos_error'])
            state = next_state
            if done:
                state = env.reset()

        results['zero_shot_rewards'].append(float(np.mean(zs_rewards)))
        results['zero_shot_rates'].append(float(np.mean(zs_rates)))
        results['zero_shot_pos_errors'].append(float(np.mean(zs_errors)))

        # Adaptation with tracking
        adapt_curve = []
        for adapt_step in range(num_adaptation_steps):
            # Collect data
            state = env.reset()
            step_rewards = []
            for step in range(50):
                action = agent.choose_action(state)
                next_state, reward, done, info = env.step(action)
                agent.memorize_test(state, action, reward, next_state)
                step_rewards.append(reward)
                state = next_state
                if done:
                    state = env.reset()

            agent.replay_test()
            adapt_curve.append(float(np.mean(step_rewards)))

        # Post-adaptation evaluation
        state = env.reset()
        ad_rewards, ad_rates, ad_errors = [], [], []
        for step in range(num_eval_steps):
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            ad_rewards.append(reward)
            ad_rates.append(info['sum_rate'])
            ad_errors.append(info['avg_pos_error'])
            state = next_state
            if done:
                state = env.reset()

        results['adapted_rewards'].append(float(np.mean(ad_rewards)))
        results['adapted_rates'].append(float(np.mean(ad_rates)))
        results['adapted_pos_errors'].append(float(np.mean(ad_errors)))
        results['adaptation_curves'].append(adapt_curve)

        improvement = np.mean(ad_rewards) - np.mean(zs_rewards)
        print(f"  [{diff.upper()}]")
        print(f"    Zero-shot: reward={np.mean(zs_rewards):.3f}, "
              f"rate={np.mean(zs_rates):.1f} Mbps, error={np.mean(zs_errors)*100:.1f} cm")
        print(f"    Adapted:   reward={np.mean(ad_rewards):.3f}, "
              f"rate={np.mean(ad_rates):.1f} Mbps, error={np.mean(ad_errors)*100:.1f} cm")
        print(f"    Improvement: {improvement:+.3f}")

    np.savez('results/adaptation_test.npz',
             **{k: np.array(v) for k, v in results.items()})
    print(f"\n  [OK] Adaptation data saved")


# =============================================================================
# Test 6: Baseline Comparisons
# =============================================================================
def run_baseline_comparisons(agent):
    """Compare Meta-SAC vs Random, No-RIS, and Fixed-RIS baselines."""
    print("\n" + "=" * 70)
    print("TEST 6: Baseline Comparisons")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=777)
    num_eval_episodes = 5
    num_steps = 100

    baselines = {
        'Meta-SAC': {'rewards': [], 'rates': [], 'pos_errors': [], 'illum': []},
        'Random': {'rewards': [], 'rates': [], 'pos_errors': [], 'illum': []},
        'No-RIS': {'rewards': [], 'rates': [], 'pos_errors': [], 'illum': []},
        'Fixed-RIS': {'rewards': [], 'rates': [], 'pos_errors': [], 'illum': []},
    }

    for ep in range(num_eval_episodes):
        config = tg.generate_task(task_id=1000 + ep)
        sys_model = VLCSystem(config)
        env = VLCEnvironment(sys_model)

        for baseline_name in baselines:
            state = env.reset()
            ep_rewards, ep_rates, ep_errors, ep_illum = [], [], [], []

            for step in range(num_steps):
                if baseline_name == 'Meta-SAC':
                    action = agent.choose_action(state)
                elif baseline_name == 'Random':
                    action = np.random.uniform(-1, 1, env.action_dim)
                elif baseline_name == 'No-RIS':
                    # High LED power, zero RIS contribution
                    action = np.zeros(env.action_dim)
                    action[:sys_model.num_leds] = 0.8  # High power
                    action[sys_model.num_leds:] = -1.0  # Minimal RIS
                elif baseline_name == 'Fixed-RIS':
                    # Moderate power, equal T/R split
                    action = np.zeros(env.action_dim)
                    action[:sys_model.num_leds] = 0.6
                    N = sys_model.num_leds
                    L = sys_model.num_ris_elements
                    action[N:N+L] = 0.4      # theta_t ~ 0.7
                    action[N+L:N+2*L] = -0.2  # theta_r ~ 0.4

                next_state, reward, done, info = env.step(action)
                ep_rewards.append(reward)
                ep_rates.append(info['sum_rate'])
                ep_errors.append(info['avg_pos_error'])
                ep_illum.append(info.get('min_illumination', 0))
                state = next_state
                if done:
                    state = env.reset()

            baselines[baseline_name]['rewards'].append(np.mean(ep_rewards))
            baselines[baseline_name]['rates'].append(np.mean(ep_rates))
            baselines[baseline_name]['pos_errors'].append(np.mean(ep_errors))
            baselines[baseline_name]['illum'].append(np.mean(ep_illum))

    # Print and save
    for name, data in baselines.items():
        print(f"  {name:12s}: reward={np.mean(data['rewards']):7.3f} | "
              f"rate={np.mean(data['rates']):6.1f} Mbps | "
              f"pos={np.mean(data['pos_errors'])*100:5.1f} cm")

    np.savez('results/baseline_comparison.npz',
             names=list(baselines.keys()),
             rewards=np.array([np.mean(d['rewards']) for d in baselines.values()]),
             rewards_std=np.array([np.std(d['rewards']) for d in baselines.values()]),
             rates=np.array([np.mean(d['rates']) for d in baselines.values()]),
             rates_std=np.array([np.std(d['rates']) for d in baselines.values()]),
             pos_errors=np.array([np.mean(d['pos_errors']) for d in baselines.values()]),
             pos_errors_std=np.array([np.std(d['pos_errors']) for d in baselines.values()]),
             illum=np.array([np.mean(d['illum']) for d in baselines.values()]),
             all_rewards={name: data['rewards'] for name, data in baselines.items()},
             all_rates={name: data['rates'] for name, data in baselines.items()})

    print(f"\n  [OK] Baseline data saved")


# =============================================================================
# Test 7: Pareto Frontier (Alpha Sweep)
# =============================================================================
def run_pareto_sweep(agent):
    """Sweep alpha parameter to show rate-positioning tradeoff."""
    print("\n" + "=" * 70)
    print("TEST 7: Rate-Positioning Pareto Frontier (Alpha Sweep)")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=42)
    config = tg.generate_adaptation_task('medium')
    alphas = np.linspace(0.0, 1.0, 11)

    pareto_rates = []
    pareto_errors = []
    pareto_rewards = []

    for alpha in alphas:
        sys_model = VLCSystem(config)
        env = VLCEnvironment(sys_model)
        env.alpha = alpha

        state = env.reset()
        rates_list, errors_list, rewards_list = [], [], []
        for step in range(100):
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            rates_list.append(info['sum_rate'])
            errors_list.append(info['avg_pos_error'])
            rewards_list.append(reward)
            state = next_state
            if done:
                state = env.reset()

        pareto_rates.append(np.mean(rates_list))
        pareto_errors.append(np.mean(errors_list))
        pareto_rewards.append(np.mean(rewards_list))

        print(f"  alpha={alpha:.1f}: rate={np.mean(rates_list):6.1f} Mbps, "
              f"pos_err={np.mean(errors_list)*100:5.1f} cm, "
              f"reward={np.mean(rewards_list):.3f}")

    np.savez('results/pareto_frontier.npz',
             alphas=alphas,
             rates=np.array(pareto_rates),
             pos_errors=np.array(pareto_errors),
             rewards=np.array(pareto_rewards))

    print(f"\n  [OK] Pareto data saved")


# =============================================================================
# Test 8: Illumination Heatmap Data
# =============================================================================
def collect_illumination_data():
    """Collect illumination distribution on the work plane."""
    print("\n" + "=" * 70)
    print("TEST 8: Illumination Heatmap Data")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=42)
    config = tg.generate_adaptation_task('medium')
    sys_model = VLCSystem(config)

    grid_points = 30
    x = np.linspace(0.3, sys_model.room_length - 0.3, grid_points)
    y = np.linspace(0.3, sys_model.room_width - 0.3, grid_points)
    X, Y = np.meshgrid(x, y)

    led_normal = np.array([0, 0, -1])
    user_normal = np.array([0, 0, 1])

    # Collect for different power levels
    power_levels = [0.5, 0.75, 1.0]  # fraction of P_max
    illum_maps = {}

    for p_frac in power_levels:
        p = np.ones(sys_model.num_leds) * config['P_led_max'] * p_frac
        illum_grid = np.zeros((grid_points, grid_points))

        for i in range(grid_points):
            for j in range(grid_points):
                point = np.array([x[j], y[i], sys_model.user_height])
                total = 0.0
                for n in range(sys_model.num_leds):
                    h = sys_model._lambertian_channel_gain(
                        sys_model.led_positions[n], point,
                        led_normal, user_normal, 1.0,
                        use_concentrator=False)
                    total += p[n] * h
                illum_grid[i, j] = sys_model.luminous_efficacy * total

        illum_maps[f'p{int(p_frac*100)}'] = illum_grid
        print(f"  P={p_frac:.0%} P_max: min={illum_grid.min():.0f}, "
              f"avg={illum_grid.mean():.0f}, max={illum_grid.max():.0f} lux")

    np.savez('results/illumination_heatmap.npz',
             X=X, Y=Y, x=x, y=y,
             room_length=sys_model.room_length,
             room_width=sys_model.room_width,
             led_positions=sys_model.led_positions[:, :2],
             min_illumination=config['min_illumination'],
             **illum_maps)

    print(f"\n  [OK] Illumination data saved")


# =============================================================================
# Test 9: Positioning Error CDF Data
# =============================================================================
def collect_positioning_cdf(agent):
    """Collect positioning error samples for CDF plot."""
    print("\n" + "=" * 70)
    print("TEST 9: Positioning Error CDF Data")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=123)
    num_samples = 500

    cdf_data = {}

    for diff in ['easy', 'medium', 'hard']:
        config = tg.generate_adaptation_task(diff)
        sys_model = VLCSystem(config)
        env = VLCEnvironment(sys_model)

        errors_meta = []
        errors_random = []

        for _ in range(num_samples):
            state = env.reset()

            # Meta-SAC action
            action = agent.choose_action(state)
            _, _, _, info = env.step(action)
            errors_meta.append(info['avg_pos_error'])

            # Random action
            state = env.reset()
            action_rand = np.random.uniform(-1, 1, env.action_dim)
            _, _, _, info_rand = env.step(action_rand)
            errors_random.append(info_rand['avg_pos_error'])

        cdf_data[f'{diff}_meta'] = np.sort(errors_meta)
        cdf_data[f'{diff}_random'] = np.sort(errors_random)

        print(f"  [{diff.upper()}] Meta-SAC median: {np.median(errors_meta)*100:.1f} cm, "
              f"Random median: {np.median(errors_random)*100:.1f} cm")

    np.savez('results/positioning_cdf.npz', **cdf_data)
    print(f"\n  [OK] CDF data saved")


# =============================================================================
# Test 10: RIS Configuration & Channel Gain Visualization Data
# =============================================================================
def collect_ris_and_channel_data(agent):
    """Collect learned RIS configs and channel gain data for visualization."""
    print("\n" + "=" * 70)
    print("TEST 10: RIS Configuration & Channel Visualization Data")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=42)
    config = tg.generate_adaptation_task('medium')
    sys_model = VLCSystem(config)
    env = VLCEnvironment(sys_model)

    # Collect learned RIS configs over multiple episodes
    theta_t_history = []
    theta_r_history = []
    led_power_history = []

    for ep in range(20):
        state = env.reset()
        for step in range(50):
            action = agent.choose_action(state)
            next_state, _, _, info = env.step(action)
            theta_t_history.append(info['theta_t'])
            theta_r_history.append(info['theta_r'])
            led_power_history.append(info['led_powers'])
            state = next_state

    # Channel gain spatial map
    grid_points = 20
    x = np.linspace(0.5, sys_model.room_length - 0.5, grid_points)
    y = np.linspace(0.5, sys_model.room_width - 0.5, grid_points)

    gain_map = np.zeros((grid_points, grid_points))
    led_normal = np.array([0, 0, -1])
    user_normal = np.array([0, 0, 1])

    for i in range(grid_points):
        for j in range(grid_points):
            point = np.array([x[j], y[i], sys_model.user_height])
            total_gain = 0
            for n in range(sys_model.num_leds):
                total_gain += sys_model._lambertian_channel_gain(
                    sys_model.led_positions[n], point,
                    led_normal, user_normal,
                    sys_model.A_pd, use_concentrator=True)
            gain_map[i, j] = total_gain

    np.savez('results/ris_channel_data.npz',
             theta_t_history=np.array(theta_t_history),
             theta_r_history=np.array(theta_r_history),
             led_power_history=np.array(led_power_history),
             gain_map=gain_map,
             gain_x=x, gain_y=y,
             led_positions=sys_model.led_positions,
             ris_positions=sys_model.ris_positions,
             room_length=sys_model.room_length,
             room_width=sys_model.room_width,
             room_height=sys_model.room_height,
             num_ris=sys_model.num_ris_elements)

    print(f"  Avg theta_t: {np.mean(theta_t_history, axis=0).mean():.3f}")
    print(f"  Avg theta_r: {np.mean(theta_r_history, axis=0).mean():.3f}")
    print(f"  Avg LED power: {np.mean(led_power_history, axis=0)}")
    print(f"  Channel gain range: [{gain_map.min():.2e}, {gain_map.max():.2e}]")
    print(f"\n  [OK] RIS/Channel data saved")


# =============================================================================
# Test 11: Task Diversity Analysis
# =============================================================================
def collect_task_diversity_data():
    """Collect data showing task distribution diversity for meta-learning."""
    print("\n" + "=" * 70)
    print("TEST 11: Task Diversity Analysis")
    print("=" * 70)

    tg = VLCTaskGenerator(seed=42)
    num_tasks = 100

    task_data = {
        'room_lengths': [], 'room_widths': [], 'room_heights': [],
        'P_led_max': [], 'lambertian_m': [], 'FoV': [],
        'bandwidth': [], 'ris_wall': [],
        'sum_rates': [], 'pos_errors': [],
    }

    for t in range(num_tasks):
        config = tg.generate_task(task_id=t)
        task_data['room_lengths'].append(config['room_length'])
        task_data['room_widths'].append(config['room_width'])
        task_data['room_heights'].append(config['room_height'])
        task_data['P_led_max'].append(config['P_led_max'])
        task_data['lambertian_m'].append(config['m'])
        task_data['FoV'].append(config['FoV'])
        task_data['bandwidth'].append(config['bandwidth'] / 1e6)
        task_data['ris_wall'].append(['north', 'south', 'east', 'west'].index(config['ris_wall']))

        # Quick eval
        sys_model = VLCSystem(config)
        user_pos = sys_model.generate_user_positions(seed=t)
        H_direct, H_LS, H_SU_t, H_SU_r = sys_model.generate_channel_matrices(user_pos)
        p = np.ones(sys_model.num_leds) * config['P_led_max']
        theta_t = np.ones(sys_model.num_ris_elements) * 0.7
        theta_r = np.ones(sys_model.num_ris_elements) * 0.3
        H_total = sys_model.compute_total_channel(H_direct, H_LS, H_SU_t, H_SU_r, theta_t, theta_r)
        _, rates, _ = sys_model.compute_snr_and_rate(H_total, p)
        pos_err, _ = sys_model.compute_positioning_error(user_pos, H_total, p)
        task_data['sum_rates'].append(float(np.sum(rates)))
        task_data['pos_errors'].append(float(np.mean(pos_err)))

    np.savez('results/task_diversity.npz',
             **{k: np.array(v) for k, v in task_data.items()})

    print(f"  Analyzed {num_tasks} tasks")
    print(f"  Room sizes: {np.min(task_data['room_lengths']):.1f}-{np.max(task_data['room_lengths']):.1f}m x "
          f"{np.min(task_data['room_widths']):.1f}-{np.max(task_data['room_widths']):.1f}m")
    print(f"  Sum rates: {np.min(task_data['sum_rates']):.0f}-{np.max(task_data['sum_rates']):.0f} Mbps")
    print(f"  Pos errors: {np.min(task_data['pos_errors'])*100:.1f}-{np.max(task_data['pos_errors'])*100:.1f} cm")
    print(f"\n  [OK] Task diversity data saved")


# =============================================================================
# Main Integration Test Runner
# =============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("VLC-STAR-RIS Meta-DRL Integration Test Suite")
    print("=" * 70)

    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    ensure_dirs()

    t_total = time.time()
    passed = 0
    failed = 0

    # Phase 1: Component tests
    try:
        test_physics()
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Physics test: {e}")
        import traceback; traceback.print_exc()
        failed += 1

    try:
        test_environment()
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Environment test: {e}")
        import traceback; traceback.print_exc()
        failed += 1

    try:
        test_agent()
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Agent test: {e}")
        import traceback; traceback.print_exc()
        failed += 1

    # Phase 2: Meta-training (produces trained agent)
    try:
        agent, task_gen = run_meta_training(
            num_meta_episodes=40,
            num_tasks=5,
            length_task=50,
            inner_updates=3,
            num_collect_steps=50,
        )
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Meta-training: {e}")
        import traceback; traceback.print_exc()
        failed += 1
        agent = None

    if agent is not None:
        # Phase 3: Evaluation tests (require trained agent)
        try:
            run_adaptation_test(agent)
            passed += 1
        except Exception as e:
            print(f"  [FAIL] Adaptation test: {e}")
            import traceback; traceback.print_exc()
            failed += 1

        try:
            run_baseline_comparisons(agent)
            passed += 1
        except Exception as e:
            print(f"  [FAIL] Baseline comparison: {e}")
            import traceback; traceback.print_exc()
            failed += 1

        try:
            run_pareto_sweep(agent)
            passed += 1
        except Exception as e:
            print(f"  [FAIL] Pareto sweep: {e}")
            import traceback; traceback.print_exc()
            failed += 1

        try:
            collect_positioning_cdf(agent)
            passed += 1
        except Exception as e:
            print(f"  [FAIL] Positioning CDF: {e}")
            import traceback; traceback.print_exc()
            failed += 1

        try:
            collect_ris_and_channel_data(agent)
            passed += 1
        except Exception as e:
            print(f"  [FAIL] RIS/Channel data: {e}")
            import traceback; traceback.print_exc()
            failed += 1

    # Phase 4: Independent data collection
    try:
        collect_illumination_data()
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Illumination data: {e}")
        import traceback; traceback.print_exc()
        failed += 1

    try:
        collect_task_diversity_data()
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Task diversity: {e}")
        import traceback; traceback.print_exc()
        failed += 1

    # Summary
    total_time = time.time() - t_total
    print("\n" + "=" * 70)
    print(f"INTEGRATION TEST SUMMARY")
    print(f"=" * 70)
    print(f"  Passed: {passed}/{passed + failed}")
    print(f"  Failed: {failed}/{passed + failed}")
    print(f"  Total time: {total_time:.0f}s")
    print(f"  Results saved in: results/")
    print("=" * 70)
