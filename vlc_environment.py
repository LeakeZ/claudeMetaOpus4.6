"""
VLC-IPAC RL Environment
========================

Wraps VLCSystem to provide standard RL interface:
  - reset() -> initial state observation
  - step(action) -> next_state, reward, done, info

State construction:
  Flattened vector of [H_direct, H_LS, H_SU_t, H_SU_r, user_pos, 
                        led_powers_norm, theta_t, theta_r]
  Normalized to prevent numerical issues.

Action mapping:
  Agent outputs [-1, 1]^d_a → mapped to physical variables:
  - LED powers: p_n = (a_n + 1)/2 * P_max
  - RIS coefficients: t_l, r_l ∈ [0, 1] with energy conservation projection

Reward function (Eq. 15 from framework):
  r(s,a) = α · R_sum/R_ref + (1-α) · max(0, 1 - ε_avg/ε_ref)
           - λ₁ · Σ_k max(0, R_min - R_k)
           - λ₂ · v_energy
           - c_base
"""

import numpy as np


class VLCEnvironment:
    """
    RL Environment for VLC-IPAC optimization.
    
    Provides the MDP interface for the SAC agent to learn
    joint LED power allocation and STAR-RIS configuration.
    """
    
    def __init__(self, vlc_system):
        """
        Args:
            vlc_system: VLCSystem instance with all physics
        """
        self.system = vlc_system
        
        # Dimensions
        self.state_dim = self.system.state_dim
        self.action_dim = self.system.action_dim
        
        # Episode parameters
        self.max_steps = 50
        self.step_count = 0
        
        # Reward parameters (Eq. 15)
        self.alpha = 0.6          # Communication-positioning trade-off
        self.R_ref = 200.0        # Reference rate for normalization [Mbps]
        self.eps_ref = 0.20       # Reference positioning error [m]
        self.lambda_rate = 5.0    # Penalty weight for rate QoS violation
        self.lambda_energy = 2.0  # Penalty weight for RIS energy conservation
        self.c_base = 0.5         # Baseline offset (ensures initial rewards negative)
        
        # Current state variables
        self.user_positions = None
        self.H_direct = None
        self.H_LS = None
        self.H_SU_t = None
        self.H_SU_r = None
        self.led_powers = None
        self.theta_t = None
        self.theta_r = None
    
    def reset(self, seed=None):
        """
        Reset environment: new user positions, fresh channel matrices.
        
        Returns:
            state: Flattened observation vector
        """
        self.step_count = 0
        
        # Generate new user positions
        self.user_positions = self.system.generate_user_positions(seed)
        
        # Compute channel matrices
        self.H_direct, self.H_LS, self.H_SU_t, self.H_SU_r = \
            self.system.generate_channel_matrices(self.user_positions)
        
        # Initialize with moderate LED powers and balanced RIS
        self.led_powers = np.ones(self.system.num_leds) * self.system.P_led_max * 0.5
        self.theta_t = np.ones(self.system.num_ris_elements) * 0.5
        self.theta_r = np.ones(self.system.num_ris_elements) * 0.5
        
        return self._get_state()
    
    def _get_state(self):
        """
        Construct flattened state observation.
        
        State = [H_direct, H_LS, H_SU_t, H_SU_r, user_pos, p_norm, θ_t, θ_r]
        
        Channel values are scaled by 1e5 to bring them into a reasonable
        range for neural network inputs (raw values are ~1e-6 to 1e-5).
        """
        # Scale channels for better neural network conditioning
        # Raw gains ~1e-6 to 1e-5 → scaled to ~0.1 to 1.0
        channel_scale = 1e5
        
        state = np.concatenate([
            self.H_direct.flatten() * channel_scale,
            self.H_LS.flatten() * channel_scale,
            self.H_SU_t.flatten() * channel_scale,
            self.H_SU_r.flatten() * channel_scale,
            self._normalize_positions(self.user_positions).flatten(),
            self.led_powers / self.system.P_led_max,   # Normalized [0, 1]
            self.theta_t,                                # Already [0, 1]
            self.theta_r,                                # Already [0, 1]
        ])
        
        # Clip to prevent extreme values
        return np.clip(state, -10.0, 10.0).astype(np.float32)
    
    def _normalize_positions(self, positions):
        """Normalize user positions to [0, 1] relative to room dimensions."""
        norm_pos = positions.copy()
        norm_pos[:, 0] /= self.system.room_length
        norm_pos[:, 1] /= self.system.room_width
        norm_pos[:, 2] /= self.system.room_height
        return norm_pos
    
    def step(self, action):
        """
        Take one optimization step.
        
        Args:
            action: (action_dim,) array in [-1, 1] from the actor network
            
        Returns:
            next_state: Observation after applying action
            reward: Scalar reward (Eq. 15)
            done: Whether episode is finished
            info: Dict with performance metrics
        """
        self.step_count += 1
        
        # --- Map actions to physical variables ---
        N = self.system.num_leds
        L = self.system.num_ris_elements
        
        action = np.clip(action, -1.0, 1.0)
        
        # LED powers: a ∈ [-1,1] → p ∈ [0, P_max]
        led_action = action[:N]
        self.led_powers = (led_action + 1) / 2 * self.system.P_led_max
        
        # RIS transmission coefficients: a ∈ [-1,1] → t ∈ [0, 1]
        t_action = action[N:N+L]
        self.theta_t = (t_action + 1) / 2
        
        # RIS reflection coefficients: a ∈ [-1,1] → r ∈ [0, 1]
        r_action = action[N+L:N+2*L]
        self.theta_r = (r_action + 1) / 2
        
        # --- Enforce energy conservation: |t_l|² + |r_l|² ≤ 1 (Eq. 3) ---
        self._project_energy_conservation()
        
        # --- Compute system performance ---
        # Total channel with current RIS configuration
        H_total = self.system.compute_total_channel(
            self.H_direct, self.H_LS, self.H_SU_t, self.H_SU_r,
            self.theta_t, self.theta_r
        )
        
        # SNR and rates
        snr, rates, P_rx = self.system.compute_snr_and_rate(H_total, self.led_powers)
        sum_rate = np.sum(rates)
        
        # Positioning
        pos_errors, est_positions = self.system.compute_positioning_error(
            self.user_positions, H_total, self.led_powers
        )
        avg_pos_error = np.mean(pos_errors)
        
        # Illumination
        min_illum, avg_illum, max_illum = self.system.compute_illumination(
            self.led_powers, grid_points=5  # Coarse grid for speed
        )
        
        # --- Compute reward (Eq. 15) ---
        reward = self._compute_reward(rates, sum_rate, avg_pos_error, min_illum)
        
        # --- Check termination ---
        done = self.step_count >= self.max_steps
        
        # --- Info dict for logging ---
        info = {
            'sum_rate': sum_rate,
            'rates': rates,
            'avg_pos_error': avg_pos_error,
            'pos_errors': pos_errors,
            'min_illumination': min_illum,
            'avg_illumination': avg_illum,
            'led_powers': self.led_powers.copy(),
            'theta_t': self.theta_t.copy(),
            'theta_r': self.theta_r.copy(),
            'snr_db': 10 * np.log10(np.maximum(snr, 1e-10)),
            'P_rx': P_rx,
            'energy_violation': self._energy_violation(),
        }
        
        return self._get_state(), reward, done, info
    
    def _project_energy_conservation(self):
        """
        Project RIS coefficients to satisfy energy conservation.
        
        Enforces: |t_l|² + |r_l|² ≤ 1  for all l (Eq. 3)
        
        If violated, scale down proportionally to satisfy the constraint.
        """
        energy = self.theta_t**2 + self.theta_r**2
        mask = energy > 1.0
        
        if np.any(mask):
            # Scale both coefficients proportionally
            scale = 1.0 / np.sqrt(energy[mask])
            self.theta_t[mask] *= scale
            self.theta_r[mask] *= scale
    
    def _energy_violation(self):
        """Compute total energy conservation violation."""
        violations = np.maximum(0, self.theta_t**2 + self.theta_r**2 - 1.0)
        return np.sum(violations)
    
    def _compute_reward(self, rates, sum_rate, avg_pos_error, min_illum):
        """
        Compute multi-objective reward following Eq. (15).
        
        r(s,a) = α · R_sum/R_ref 
               + (1-α) · max(0, 1 - ε_avg/ε_ref)
               - λ₁ · Σ_k max(0, R_min - R_k)
               - λ₂ · v_energy
               - λ₃ · max(0, I_min - I_actual) / I_min
               - c_base
        
        The reward is designed so that:
          - Random agent gets negative rewards (due to c_base)
          - Good allocation gets positive rewards
          - Constraint violations add penalties
        """
        # Communication objective: normalized sum rate
        rate_score = self.alpha * sum_rate / self.R_ref
        
        # Positioning objective: inverted normalized error
        pos_score = (1 - self.alpha) * max(0.0, 1.0 - avg_pos_error / self.eps_ref)
        
        # Penalty: per-user rate QoS violation (C1)
        rate_penalty = 0.0
        for k in range(self.system.num_users):
            violation = max(0.0, self.system.min_rate_threshold - rates[k])
            rate_penalty += violation / max(self.system.min_rate_threshold, 1.0)
        rate_penalty *= self.lambda_rate
        
        # Penalty: energy conservation violation (C4)
        # After projection this should be ~0, but penalize any residual
        energy_penalty = self.lambda_energy * self._energy_violation()
        
        # Penalty: illumination violation (C5)
        illum_penalty = 0.0
        if min_illum < self.system.min_illumination:
            illum_gap = (self.system.min_illumination - min_illum) / self.system.min_illumination
            illum_penalty = 2.0 * illum_gap  # Scale illumination penalty
        
        # Total reward
        reward = rate_score + pos_score - rate_penalty - energy_penalty - illum_penalty - self.c_base
        
        return float(reward)
