"""
Publication-Quality Plot Generator for VLC-STAR-RIS Meta-DRL Paper
===================================================================

Generates IEEE-style figures from integration test results:

  Fig 1: Meta-training convergence (reward, sum rate, positioning error)
  Fig 2: Adaptation performance (zero-shot vs few-shot bar chart)
  Fig 3: Baseline comparison (grouped bar chart)
  Fig 4: Rate-positioning Pareto frontier (alpha sweep)
  Fig 5: Illumination distribution heatmap
  Fig 6: Positioning error CDF
  Fig 7: Learned RIS configuration analysis
  Fig 8: Channel gain spatial distribution
  Fig 9: Task diversity scatter plots
  Fig 10: Adaptation learning curves per difficulty

Usage:
    python generate_plots.py

Requires: results/ directory populated by run_integration_test.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as ticker

# =============================================================================
# IEEE Publication Style Configuration
# =============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
    'axes.linewidth': 0.8,
})

# Color palette (colorblind-friendly)
COLORS = {
    'meta_sac': '#2176AE',     # Blue
    'random': '#D32F2F',       # Red
    'no_ris': '#7B1FA2',       # Purple
    'fixed_ris': '#388E3C',    # Green
    'easy': '#4CAF50',         # Light green
    'medium': '#FF9800',       # Orange
    'hard': '#F44336',         # Red
    'zero_shot': '#90CAF9',    # Light blue
    'adapted': '#1565C0',      # Dark blue
    'accent': '#E65100',       # Dark orange
}

# IEEE column width: 3.5 inches (single), 7.16 inches (double)
COL_W = 3.5
DCOL_W = 7.16

RESULTS_DIR = 'results'
PLOTS_DIR = 'plots'


def ensure_plots_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)


def smooth(data, window=5):
    """Simple moving average smoothing."""
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode='valid')


# =============================================================================
# Fig 1: Meta-Training Convergence
# =============================================================================
def plot_meta_convergence():
    """Three-panel convergence plot: reward, sum rate, positioning error."""
    data = np.load(f'{RESULTS_DIR}/meta_training.npz', allow_pickle=True)
    rewards = data['meta_rewards']
    rates = data['meta_sum_rates']
    pos_errors = data['meta_pos_errors'] * 100  # Convert to cm

    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 5.0), sharex=True)

    episodes = np.arange(len(rewards))
    w = min(5, max(1, len(rewards) // 8))

    # Panel (a): Average reward
    ax = axes[0]
    ax.plot(episodes, rewards, alpha=0.3, color=COLORS['meta_sac'], linewidth=0.8)
    if len(rewards) > w:
        smoothed = smooth(rewards, w)
        ax.plot(np.arange(len(smoothed)) + w//2, smoothed,
                color=COLORS['meta_sac'], linewidth=2.0, label='Smoothed')
    ax.set_ylabel('Average Reward')
    ax.set_title('(a) Meta-Training Reward Convergence')
    ax.legend(loc='lower right')

    # Panel (b): Sum rate
    ax = axes[1]
    ax.plot(episodes, rates, alpha=0.3, color=COLORS['easy'], linewidth=0.8)
    if len(rates) > w:
        smoothed = smooth(rates, w)
        ax.plot(np.arange(len(smoothed)) + w//2, smoothed,
                color=COLORS['easy'], linewidth=2.0, label='Smoothed')
    ax.set_ylabel('Sum Rate (Mbps)')
    ax.set_title('(b) Sum Rate During Training')
    ax.legend(loc='lower right')

    # Panel (c): Positioning error
    ax = axes[2]
    ax.plot(episodes, pos_errors, alpha=0.3, color=COLORS['hard'], linewidth=0.8)
    if len(pos_errors) > w:
        smoothed = smooth(pos_errors, w)
        ax.plot(np.arange(len(smoothed)) + w//2, smoothed,
                color=COLORS['hard'], linewidth=2.0, label='Smoothed')
    ax.set_ylabel('Pos. Error (cm)')
    ax.set_xlabel('Meta-Episode')
    ax.set_title('(c) Positioning Error During Training')
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig1_meta_convergence.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig1_meta_convergence.png')
    plt.close()
    print("  Fig 1: Meta-training convergence saved")


# =============================================================================
# Fig 2: Adaptation Performance (Zero-Shot vs Few-Shot)
# =============================================================================
def plot_adaptation_performance():
    """Grouped bar chart: zero-shot vs adapted for easy/medium/hard."""
    data = np.load(f'{RESULTS_DIR}/adaptation_test.npz', allow_pickle=True)
    difficulties = list(data['difficulties'])
    zs_rewards = data['zero_shot_rewards']
    ad_rewards = data['adapted_rewards']
    zs_rates = data['zero_shot_rates']
    ad_rates = data['adapted_rates']
    zs_errors = data['zero_shot_pos_errors'] * 100
    ad_errors = data['adapted_pos_errors'] * 100

    fig, axes = plt.subplots(1, 3, figsize=(DCOL_W, 2.5))
    x = np.arange(len(difficulties))
    width = 0.35

    # (a) Reward
    ax = axes[0]
    bars1 = ax.bar(x - width/2, zs_rewards, width, label='Zero-Shot',
                   color=COLORS['zero_shot'], edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, ad_rewards, width, label='Adapted',
                   color=COLORS['adapted'], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Average Reward')
    ax.set_title('(a) Reward')
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in difficulties])
    ax.legend()

    # (b) Sum Rate
    ax = axes[1]
    ax.bar(x - width/2, zs_rates, width, label='Zero-Shot',
           color=COLORS['zero_shot'], edgecolor='black', linewidth=0.5)
    ax.bar(x + width/2, ad_rates, width, label='Adapted',
           color=COLORS['adapted'], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Sum Rate (Mbps)')
    ax.set_title('(b) Sum Rate')
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in difficulties])
    ax.legend()

    # (c) Positioning Error
    ax = axes[2]
    ax.bar(x - width/2, zs_errors, width, label='Zero-Shot',
           color=COLORS['zero_shot'], edgecolor='black', linewidth=0.5)
    ax.bar(x + width/2, ad_errors, width, label='Adapted',
           color=COLORS['adapted'], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Pos. Error (cm)')
    ax.set_title('(c) Positioning Error')
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in difficulties])
    ax.legend()

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig2_adaptation_performance.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig2_adaptation_performance.png')
    plt.close()
    print("  Fig 2: Adaptation performance saved")


# =============================================================================
# Fig 3: Baseline Comparison
# =============================================================================
def plot_baseline_comparison():
    """Grouped bar chart comparing Meta-SAC to baselines."""
    data = np.load(f'{RESULTS_DIR}/baseline_comparison.npz', allow_pickle=True)
    names = list(data['names'])
    rates = data['rates']
    rates_std = data['rates_std']
    pos_errors = data['pos_errors'] * 100
    pos_errors_std = data['pos_errors_std'] * 100

    fig, axes = plt.subplots(1, 2, figsize=(DCOL_W, 2.8))
    x = np.arange(len(names))
    colors = [COLORS['meta_sac'], COLORS['random'], COLORS['no_ris'], COLORS['fixed_ris']]

    # (a) Sum Rate
    ax = axes[0]
    bars = ax.bar(x, rates, yerr=rates_std, capsize=3,
                  color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Sum Rate (Mbps)')
    ax.set_title('(a) Sum Rate Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right')

    # (b) Positioning Error
    ax = axes[1]
    bars = ax.bar(x, pos_errors, yerr=pos_errors_std, capsize=3,
                  color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Positioning Error (cm)')
    ax.set_title('(b) Positioning Error Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right')

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig3_baseline_comparison.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig3_baseline_comparison.png')
    plt.close()
    print("  Fig 3: Baseline comparison saved")


# =============================================================================
# Fig 4: Pareto Frontier (Rate vs Positioning)
# =============================================================================
def plot_pareto_frontier():
    """Rate-positioning tradeoff as alpha varies."""
    data = np.load(f'{RESULTS_DIR}/pareto_frontier.npz')
    alphas = data['alphas']
    rates = data['rates']
    pos_errors = data['pos_errors'] * 100  # to cm

    fig, ax = plt.subplots(figsize=(COL_W, 2.8))

    # Color-code by alpha value
    scatter = ax.scatter(rates, pos_errors, c=alphas, cmap='RdYlBu_r',
                         s=80, edgecolors='black', linewidths=0.5, zorder=5)
    ax.plot(rates, pos_errors, '--', color='gray', alpha=0.5, linewidth=1.0, zorder=3)

    # Annotate endpoints
    ax.annotate(r'$\alpha=0$ (sensing)', (rates[0], pos_errors[0]),
                textcoords="offset points", xytext=(10, 8), fontsize=7.5,
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))
    ax.annotate(r'$\alpha=1$ (comm.)', (rates[-1], pos_errors[-1]),
                textcoords="offset points", xytext=(-15, 10), fontsize=7.5,
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))

    cbar = plt.colorbar(scatter, ax=ax, label=r'$\alpha$ (comm. weight)')
    ax.set_xlabel('Sum Rate (Mbps)')
    ax.set_ylabel('Positioning Error (cm)')
    ax.set_title('IPAC Pareto Frontier')

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig4_pareto_frontier.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig4_pareto_frontier.png')
    plt.close()
    print("  Fig 4: Pareto frontier saved")


# =============================================================================
# Fig 5: Illumination Distribution Heatmap
# =============================================================================
def plot_illumination_heatmap():
    """Work-plane illumination heatmap with LED positions."""
    data = np.load(f'{RESULTS_DIR}/illumination_heatmap.npz')
    X = data['X']
    Y = data['Y']
    illum = data['p100']  # Full power
    led_pos = data['led_positions']
    room_length = float(data['room_length'])
    room_width = float(data['room_width'])
    min_illum = float(data['min_illumination'])

    fig, ax = plt.subplots(figsize=(COL_W + 0.5, 3.0))

    # Heatmap
    im = ax.pcolormesh(X, Y, illum, cmap='YlOrRd', shading='gouraud')
    cbar = plt.colorbar(im, ax=ax, label='Illumination (lux)')

    # Min illumination contour
    CS = ax.contour(X, Y, illum, levels=[min_illum],
                    colors='blue', linewidths=1.5, linestyles='--')
    ax.clabel(CS, fmt=f'{min_illum:.0f} lux', fontsize=7)

    # LED positions
    ax.scatter(led_pos[:, 0], led_pos[:, 1], marker='*', s=200,
               c='white', edgecolors='black', linewidths=1.0, zorder=10,
               label='LED positions')

    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(f'Work-Plane Illumination ({room_length:.0f}x{room_width:.0f}m room)')
    ax.set_xlim(0, room_length)
    ax.set_ylim(0, room_width)
    ax.set_aspect('equal')
    ax.legend(loc='upper right', fontsize=7)

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig5_illumination_heatmap.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig5_illumination_heatmap.png')
    plt.close()
    print("  Fig 5: Illumination heatmap saved")


# =============================================================================
# Fig 6: Positioning Error CDF
# =============================================================================
def plot_positioning_cdf():
    """CDF of positioning error for Meta-SAC vs Random across difficulties."""
    data = np.load(f'{RESULTS_DIR}/positioning_cdf.npz')

    fig, ax = plt.subplots(figsize=(COL_W, 2.8))

    for diff, color in [('easy', COLORS['easy']), ('medium', COLORS['medium']),
                         ('hard', COLORS['hard'])]:
        errors_meta = data[f'{diff}_meta'] * 100  # to cm
        errors_rand = data[f'{diff}_random'] * 100
        cdf_y = np.arange(1, len(errors_meta) + 1) / len(errors_meta)

        ax.plot(np.sort(errors_meta), cdf_y, '-', color=color, linewidth=1.8,
                label=f'Meta-SAC ({diff})')
        ax.plot(np.sort(errors_rand), cdf_y, ':', color=color, linewidth=1.2,
                alpha=0.6, label=f'Random ({diff})')

    ax.set_xlabel('Positioning Error (cm)')
    ax.set_ylabel('CDF')
    ax.set_title('Positioning Error Distribution')
    ax.legend(loc='lower right', fontsize=7, ncol=2)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig6_positioning_cdf.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig6_positioning_cdf.png')
    plt.close()
    print("  Fig 6: Positioning error CDF saved")


# =============================================================================
# Fig 7: Learned RIS Configuration
# =============================================================================
def plot_ris_configuration():
    """Visualization of learned RIS T/R coefficients and LED powers."""
    data = np.load(f'{RESULTS_DIR}/ris_channel_data.npz')
    theta_t = data['theta_t_history']
    theta_r = data['theta_r_history']
    led_powers = data['led_power_history']
    num_ris = int(data['num_ris'])

    fig = plt.figure(figsize=(DCOL_W, 3.5))
    gs = fig.add_gridspec(1, 3)

    # (a) Average RIS coefficients per element
    ax = fig.add_subplot(gs[0])
    avg_t = np.mean(theta_t, axis=0)
    avg_r = np.mean(theta_r, axis=0)
    elements = np.arange(num_ris)
    width = 0.35

    ax.bar(elements - width/2, avg_t, width, label=r'$\theta_t$ (Trans.)',
           color=COLORS['meta_sac'], edgecolor='black', linewidth=0.3)
    ax.bar(elements + width/2, avg_r, width, label=r'$\theta_r$ (Refl.)',
           color=COLORS['accent'], edgecolor='black', linewidth=0.3)
    ax.set_xlabel('RIS Element Index')
    ax.set_ylabel('Average Coefficient')
    ax.set_title('(a) RIS Configuration')
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1)

    # (b) Energy conservation check: t^2 + r^2
    ax = fig.add_subplot(gs[1])
    energy = avg_t**2 + avg_r**2
    colors_energy = ['#4CAF50' if e <= 1.0 else '#F44336' for e in energy]
    ax.bar(elements, energy, color=colors_energy, edgecolor='black', linewidth=0.3)
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1.0, label=r'$|\theta_t|^2+|\theta_r|^2=1$')
    ax.set_xlabel('RIS Element Index')
    ax.set_ylabel(r'$|\theta_t|^2 + |\theta_r|^2$')
    ax.set_title('(b) Energy Conservation')
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.3)

    # (c) LED power distribution
    ax = fig.add_subplot(gs[2])
    avg_p = np.mean(led_powers, axis=0)
    std_p = np.std(led_powers, axis=0)
    leds = np.arange(len(avg_p))
    ax.bar(leds, avg_p, yerr=std_p, capsize=4,
           color=[COLORS['meta_sac'], COLORS['easy'], COLORS['medium'], COLORS['hard']],
           edgecolor='black', linewidth=0.5)
    ax.set_xlabel('LED Index')
    ax.set_ylabel('Power (W)')
    ax.set_title('(c) LED Power Allocation')
    ax.set_xticks(leds)
    ax.set_xticklabels([f'LED {i+1}' for i in leds], rotation=15)

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig7_ris_configuration.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig7_ris_configuration.png')
    plt.close()
    print("  Fig 7: RIS configuration saved")


# =============================================================================
# Fig 8: Channel Gain Spatial Distribution
# =============================================================================
def plot_channel_gain_map():
    """Spatial map of direct channel gains on the work plane."""
    data = np.load(f'{RESULTS_DIR}/ris_channel_data.npz')
    gain_map = data['gain_map']
    x = data['gain_x']
    y = data['gain_y']
    led_pos = data['led_positions']
    ris_pos = data['ris_positions']
    room_length = float(data['room_length'])
    room_width = float(data['room_width'])

    X, Y = np.meshgrid(x, y)

    fig, ax = plt.subplots(figsize=(COL_W + 0.5, 3.0))

    # Channel gain in dB scale (relative to max)
    gain_db = 10 * np.log10(np.maximum(gain_map, 1e-15) / gain_map.max())

    im = ax.pcolormesh(X, Y, gain_db, cmap='viridis', shading='gouraud',
                       vmin=-20, vmax=0)
    cbar = plt.colorbar(im, ax=ax, label='Normalized Gain (dB)')

    # LED positions
    ax.scatter(led_pos[:, 0], led_pos[:, 1], marker='*', s=200,
               c='white', edgecolors='black', linewidths=1.0, zorder=10,
               label='LEDs')

    # RIS positions
    ax.scatter(ris_pos[:, 0], ris_pos[:, 1], marker='s', s=30,
               c='cyan', edgecolors='black', linewidths=0.5, zorder=10,
               label='RIS elements')

    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('Direct Channel Gain Distribution')
    ax.set_xlim(0, room_length)
    ax.set_ylim(0, room_width)
    ax.set_aspect('equal')
    ax.legend(loc='upper right', fontsize=7)

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig8_channel_gain_map.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig8_channel_gain_map.png')
    plt.close()
    print("  Fig 8: Channel gain map saved")


# =============================================================================
# Fig 9: Task Diversity Analysis
# =============================================================================
def plot_task_diversity():
    """Scatter plots showing meta-learning task distribution diversity."""
    data = np.load(f'{RESULTS_DIR}/task_diversity.npz')

    fig, axes = plt.subplots(2, 2, figsize=(DCOL_W, 4.5))

    # (a) Room size vs Sum rate
    ax = axes[0, 0]
    room_area = data['room_lengths'] * data['room_widths']
    scatter = ax.scatter(room_area, data['sum_rates'], c=data['lambertian_m'],
                         cmap='Set1', s=25, alpha=0.7, edgecolors='black', linewidths=0.3)
    ax.set_xlabel('Room Area (m$^2$)')
    ax.set_ylabel('Sum Rate (Mbps)')
    ax.set_title('(a) Room Area vs Sum Rate')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Lambertian m', fontsize=7)

    # (b) FoV vs Positioning error
    ax = axes[0, 1]
    scatter = ax.scatter(data['FoV'], data['pos_errors'] * 100,
                         c=data['P_led_max'], cmap='plasma',
                         s=25, alpha=0.7, edgecolors='black', linewidths=0.3)
    ax.set_xlabel('FoV (degrees)')
    ax.set_ylabel('Positioning Error (cm)')
    ax.set_title('(b) FoV vs Positioning Error')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('P_max (W)', fontsize=7)

    # (c) Bandwidth vs Sum rate
    ax = axes[1, 0]
    scatter = ax.scatter(data['bandwidth'], data['sum_rates'],
                         c=data['room_heights'], cmap='coolwarm',
                         s=25, alpha=0.7, edgecolors='black', linewidths=0.3)
    ax.set_xlabel('Bandwidth (MHz)')
    ax.set_ylabel('Sum Rate (Mbps)')
    ax.set_title('(c) Bandwidth vs Sum Rate')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Height (m)', fontsize=7)

    # (d) Sum rate histogram
    ax = axes[1, 1]
    ax.hist(data['sum_rates'], bins=20, color=COLORS['meta_sac'],
            edgecolor='black', linewidth=0.5, alpha=0.8)
    ax.axvline(np.mean(data['sum_rates']), color='red', linestyle='--',
               label=f"Mean: {np.mean(data['sum_rates']):.0f} Mbps")
    ax.set_xlabel('Sum Rate (Mbps)')
    ax.set_ylabel('Count')
    ax.set_title('(d) Task Sum Rate Distribution')
    ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig9_task_diversity.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig9_task_diversity.png')
    plt.close()
    print("  Fig 9: Task diversity saved")


# =============================================================================
# Fig 10: Adaptation Learning Curves
# =============================================================================
def plot_adaptation_curves():
    """Per-difficulty adaptation learning curves."""
    data = np.load(f'{RESULTS_DIR}/adaptation_test.npz', allow_pickle=True)
    difficulties = list(data['difficulties'])
    curves = data['adaptation_curves']
    zs_rewards = data['zero_shot_rewards']

    fig, ax = plt.subplots(figsize=(COL_W, 2.8))

    diff_colors = {'easy': COLORS['easy'], 'medium': COLORS['medium'], 'hard': COLORS['hard']}
    diff_markers = {'easy': 'o', 'medium': 's', 'hard': '^'}

    for i, diff in enumerate(difficulties):
        curve = curves[i]
        steps = np.arange(1, len(curve) + 1)

        # Plot zero-shot as step 0
        full_curve = np.concatenate([[zs_rewards[i]], curve])
        full_steps = np.arange(len(full_curve))

        ax.plot(full_steps, full_curve, '-' + diff_markers[diff],
                color=diff_colors[diff], label=diff.capitalize(),
                markersize=4, linewidth=1.5)

    ax.axvline(x=0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.text(0.3, ax.get_ylim()[1] * 0.95, 'Zero-shot', fontsize=7,
            color='gray', va='top')

    ax.set_xlabel('Adaptation Steps')
    ax.set_ylabel('Average Reward')
    ax.set_title('Few-Shot Adaptation Curves')
    ax.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/fig10_adaptation_curves.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig10_adaptation_curves.png')
    plt.close()
    print("  Fig 10: Adaptation curves saved")


# =============================================================================
# Combined Summary Figure for Paper
# =============================================================================
def plot_paper_summary():
    """
    Combined 2x3 summary figure suitable for the main body of the paper.
    Includes: convergence, adaptation, baselines, Pareto, illumination, CDF.
    """
    # Constrained layout keeps titles, labels and colorbars from overlapping
    fig = plt.figure(figsize=(DCOL_W, 5.6), layout='constrained')
    gs = fig.add_gridspec(2, 3)

    # (a) Meta-training convergence
    data = np.load(f'{RESULTS_DIR}/meta_training.npz', allow_pickle=True)
    rewards = data['meta_rewards']
    ax = fig.add_subplot(gs[0, 0])
    episodes = np.arange(len(rewards))
    ax.plot(episodes, rewards, alpha=0.3, color=COLORS['meta_sac'], linewidth=0.8)
    w = min(5, max(1, len(rewards) // 8))
    if len(rewards) > w:
        sm = smooth(rewards, w)
        ax.plot(np.arange(len(sm)) + w//2, sm, color=COLORS['meta_sac'], linewidth=2.0)
    ax.set_xlabel('Meta-Episode')
    ax.set_ylabel('Average Reward')
    ax.set_title('(a) Meta-Training Convergence')

    # (b) Adaptation bar chart
    data_ad = np.load(f'{RESULTS_DIR}/adaptation_test.npz', allow_pickle=True)
    ax = fig.add_subplot(gs[0, 1])
    diffs = list(data_ad['difficulties'])
    x = np.arange(len(diffs))
    width = 0.35
    ax.bar(x - width/2, data_ad['zero_shot_rates'], width, label='Zero-Shot',
           color=COLORS['zero_shot'], edgecolor='black', linewidth=0.5)
    ax.bar(x + width/2, data_ad['adapted_rates'], width, label='Adapted',
           color=COLORS['adapted'], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Sum Rate (Mbps)')
    ax.set_title('(b) Few-Shot Adaptation')
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in diffs])
    ax.legend(fontsize=7)

    # (c) Baseline comparison
    data_bl = np.load(f'{RESULTS_DIR}/baseline_comparison.npz', allow_pickle=True)
    ax = fig.add_subplot(gs[0, 2])
    names = list(data_bl['names'])
    colors_bar = [COLORS['meta_sac'], COLORS['random'], COLORS['no_ris'], COLORS['fixed_ris']]
    ax.bar(np.arange(len(names)), data_bl['rates'], yerr=data_bl['rates_std'],
           capsize=3, color=colors_bar, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Sum Rate (Mbps)')
    ax.set_title('(c) Baseline Comparison')
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=20, ha='right', fontsize=7)

    # (d) Pareto frontier
    data_p = np.load(f'{RESULTS_DIR}/pareto_frontier.npz')
    ax = fig.add_subplot(gs[1, 0])
    scatter = ax.scatter(data_p['rates'], data_p['pos_errors'] * 100,
                         c=data_p['alphas'], cmap='RdYlBu_r', s=60,
                         edgecolors='black', linewidths=0.5)
    ax.plot(data_p['rates'], data_p['pos_errors'] * 100, '--', color='gray', alpha=0.4)
    plt.colorbar(scatter, ax=ax, label=r'$\alpha$')
    ax.set_xlabel('Sum Rate (Mbps)')
    ax.set_ylabel('Pos. Error (cm)')
    ax.set_title('(d) IPAC Pareto Frontier')

    # (e) Illumination heatmap
    data_il = np.load(f'{RESULTS_DIR}/illumination_heatmap.npz')
    ax = fig.add_subplot(gs[1, 1])
    im = ax.pcolormesh(data_il['X'], data_il['Y'], data_il['p100'],
                       cmap='YlOrRd', shading='gouraud')
    plt.colorbar(im, ax=ax, label='Lux')
    ax.scatter(data_il['led_positions'][:, 0], data_il['led_positions'][:, 1],
               marker='*', s=100, c='white', edgecolors='black', linewidths=0.8)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('(e) Illumination (lux)')
    ax.set_aspect('equal')

    # (f) Positioning CDF
    data_cdf = np.load(f'{RESULTS_DIR}/positioning_cdf.npz')
    ax = fig.add_subplot(gs[1, 2])
    for diff, color in [('easy', COLORS['easy']), ('medium', COLORS['medium']),
                         ('hard', COLORS['hard'])]:
        errors = data_cdf[f'{diff}_meta'] * 100
        cdf_y = np.arange(1, len(errors) + 1) / len(errors)
        ax.plot(np.sort(errors), cdf_y, '-', color=color, linewidth=1.5,
                label=f'{diff.capitalize()}')
    ax.set_xlabel('Pos. Error (cm)')
    ax.set_ylabel('CDF')
    ax.set_title('(f) Positioning Error CDF')
    ax.legend(fontsize=7)
    ax.set_xlim(left=0)

    plt.savefig(f'{PLOTS_DIR}/fig_paper_summary.pdf')
    plt.savefig(f'{PLOTS_DIR}/fig_paper_summary.png')
    plt.close()
    print("  Summary: Combined paper figure saved")


# =============================================================================
# Main
# =============================================================================
def generate_all():
    """Generate every figure whose input data exists. Returns (generated, failed)."""
    print("=" * 70)
    print("Generating Publication-Quality Plots for VLC-STAR-RIS Meta-DRL Paper")
    print("=" * 70)

    ensure_plots_dir()

    plots_generated = 0
    plots_failed = 0

    plot_functions = [
        ('Meta-training convergence', plot_meta_convergence, 'meta_training.npz'),
        ('Adaptation performance', plot_adaptation_performance, 'adaptation_test.npz'),
        ('Baseline comparison', plot_baseline_comparison, 'baseline_comparison.npz'),
        ('Pareto frontier', plot_pareto_frontier, 'pareto_frontier.npz'),
        ('Illumination heatmap', plot_illumination_heatmap, 'illumination_heatmap.npz'),
        ('Positioning CDF', plot_positioning_cdf, 'positioning_cdf.npz'),
        ('RIS configuration', plot_ris_configuration, 'ris_channel_data.npz'),
        ('Channel gain map', plot_channel_gain_map, 'ris_channel_data.npz'),
        ('Task diversity', plot_task_diversity, 'task_diversity.npz'),
        ('Adaptation curves', plot_adaptation_curves, 'adaptation_test.npz'),
    ]

    for name, func, required_file in plot_functions:
        if os.path.exists(f'{RESULTS_DIR}/{required_file}'):
            try:
                func()
                plots_generated += 1
            except Exception as e:
                print(f"  [FAIL] {name}: {e}")
                import traceback; traceback.print_exc()
                plots_failed += 1
        else:
            print(f"  [SKIP] {name}: {required_file} not found")
            plots_failed += 1

    # Combined summary figure
    required_summary = ['meta_training.npz', 'adaptation_test.npz',
                        'baseline_comparison.npz', 'pareto_frontier.npz',
                        'illumination_heatmap.npz', 'positioning_cdf.npz']
    if all(os.path.exists(f'{RESULTS_DIR}/{f}') for f in required_summary):
        try:
            with plt.rc_context({'axes.titlesize': 9, 'axes.labelsize': 9,
                                 'xtick.labelsize': 8, 'ytick.labelsize': 8}):
                plot_paper_summary()
            plots_generated += 1
        except Exception as e:
            print(f"  [FAIL] Paper summary: {e}")
            plots_failed += 1
    else:
        print(f"  [SKIP] Paper summary: missing prerequisite data files")

    print(f"\n{'=' * 70}")
    print(f"Plots generated: {plots_generated}, Failed/Skipped: {plots_failed}")
    print(f"Output directory: {os.path.abspath(PLOTS_DIR)}")
    print(f"{'=' * 70}")
    return plots_generated, plots_failed


if __name__ == "__main__":
    generate_all()
