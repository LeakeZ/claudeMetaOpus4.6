# Phase 3: RF ISAC → VLC IPAC Systematic Adaptation
## Complete Component-by-Component Mapping with Implementation Strategy

---

## 1. REFERENCE PAPER ANALYSIS: Eghbali et al. (IEEE WCL 2024)

### 1.1 Paper Architecture Summary

The reference paper implements Meta-SAC for STAR-RIS-aided ISAC with these components:

**System**: BS (N=4 antennas) → STAR-RIS (L=3×3=9 elements) → M=4 mobile users (transmission side) + K=3 targets (reflection side)

**Optimization Variables**:
- Beamforming vectors: w_m ∈ ℂ^{N×1} for each user
- STAR-RIS transmission phase: Θ_t = √β_t · diag(e^{jφ_1^t},...,e^{jφ_L^t})
- STAR-RIS reflection phase: Θ_r = √β_r · diag(e^{jφ_1^r},...,e^{jφ_L^r})
- Sensing signal covariance: R₀

**Objective**: max (R_T + P_eff) where R_T = normalized total rate, P_eff = normalized total sensing power

**Constraints**: Min target illumination power P_T, max BS power P_max, min user rate R_min

### 1.2 Meta-Learning Structure (from code)

```
Meta-Training (T=15 episodes, 10 tasks, 50 timesteps each):
  For each episode e:
    For each task t (random user/target locations):
      - Initialize environment with new locations
      - Create agent with task-specific buffer indexing
      - Run SAC for time_steps (inner loop = replay_tra)
      - Compute validation losses (replay_val - no gradient steps)
      - Accumulate meta-losses across tasks
    Global update: agent.OPT(accumulated_losses)  ← outer loop

Meta-Adaptation (T=5500 episodes, 1 task, 15 timesteps):
  - Load meta-trained model
  - New environment (different user/target positions)
  - Continue SAC training (replay_test) with meta-initialized weights
  - Fast convergence due to meta-learned initialization
```

### 1.3 Key Code Architecture Observations

| Component | RF Implementation | Notes |
|-----------|------------------|-------|
| **Buffer** | Task-indexed: `t * length_task + (episode * num_task * length_task)` | Enables task-specific sampling |
| **Agent** | SAC with Value network (older formulation) | Has replay_tra (train), replay_val (no-step), OPT (meta-update) |
| **State** | G, h_t_total, h_r_total, W, Θ_t, Θ_r, x0 flattened + (episode, obj) | 254-dimensional |
| **Action** | W (real+imag), Θ_t phases, Θ_r phases, x0 (real+imag) | 45-dimensional |
| **Reward** | -100 base + 10×obj if constraints satisfied | Sparse reward structure |
| **Channel** | Complex RF with path loss, Rician fading, array response vectors | Coherent processing |

---

## 2. COMPONENT-BY-COMPONENT RF → VLC MAPPING

### 2.1 Channel Model Transformation

#### RF Channel (Reference Paper)

```
Direct BS→User:  h̄_m^H = √(C₀(d_{BU,m}/d₀)^{-α}) · a_N^H(θ,ζ)
STAR-RIS→User:   h_m^H = √(C₀(d_{SU,m}/d₀)^{-α}) · a_L^H(θ,ζ)  
BS→STAR-RIS:     G = √(C₀(d_{SB}/d₀)^{-α}) · [κ/(κ+1)·G_LoS + 1/(κ+1)·G_NLoS]
Combined:        h̃_m^H = h̄_m^H + h_m^H · Θ_t · G
```

**Key characteristics**: Complex-valued, coherent beamforming, array response vectors, Rician fading

#### VLC Channel (Our Adaptation)

```
Direct LED→User: H_direct(k,n) = [(m+1)/(2πd²)] · cos^m(φ) · T_s(ψ) · g(ψ) · A_pd · cos(ψ)
                  where m = -ln2/ln(cos(Φ_{1/2}))  (Lambertian order)
                  
LED→STAR-RIS:    H_LS(l,n) = [(m+1)/(2πd²_{LS})] · cos^m(φ_{LS}) · cos(ψ_{LS}) · A_element

STAR-RIS→User:   H_SU(k,l) = [1/(2πd²_{SU})] · T_s(ψ) · g(ψ) · A_pd · cos(ψ_{SU})
  Transmitted:    h_t_vlc(k) = H_SU_t(k,:) · diag(t₁,...,t_L) · H_LS(:,n)
  Reflected:      h_r_vlc(k) = H_SU_r(k,:) · diag(r₁,...,r_L) · H_LS(:,n)
  
Combined:        H_total(k,n) = H_direct(k,n) + Σ_l [t_l · H_SU_t(k,l) · H_LS(l,n)]
                                               + Σ_l [r_l · H_SU_r(k,l) · H_LS(l,n)]
```

**Key characteristics**: Real-valued (intensity modulation), Lambertian radiation pattern, geometric LoS, no fading

#### Critical Differences Table

| Aspect | RF (Reference) | VLC (Ours) | Implication |
|--------|---------------|------------|-------------|
| Signal type | Complex baseband | Real, non-negative (IM/DD) | Actions must output real power values |
| Channel values | Complex, ~0.01 | Real, ~10⁻⁶ to 10⁻⁵ | Need careful scaling in state normalization |
| Beamforming | Complex vectors w_m | Real power allocation p_n | Reduces action complexity |
| Phase shifts | e^{jφ} (unit modulus) | Amplitude + angle (t_l, r_l) | STAR-RIS elements: |t_l|²+|r_l|²≤1 |
| Noise | AWGN: σ² | Shot + thermal + ambient | Noise is signal-dependent |
| Capacity | log₂(1+SINR) | 0.25·B·log₂(1+SNR/(2πe)) | Lower spectral efficiency |
| Fading | Rician (time-varying) | Deterministic LoS (geometry-dependent) | Tasks vary by geometry, not fading |
| Sensing → Positioning | Radar echo power | RSS-based positioning | Fundamentally different measurement model |

### 2.2 Optimization Problem Transformation

#### RF Problem (Eq. 13 in paper)
```
max_{w_m, Θ_t, Θ_r}  R_T + P_eff
s.t.  P_k ≥ P_T,  ∀k                    (min target illumination)
      Σ||w_m||² + Tr{R₀} ≤ P_max        (BS power budget)
      R_m ≥ R_min,  ∀m                   (min user rate)
```

#### VLC-IPAC Problem (Our Formulation)
```
max_{p_n, t_l, r_l}  α·R_sum + (1-α)·f_pos
s.t.  R_k ≥ R_min,  ∀k                       (min user rate QoS)
      Σ p_n ≤ P_max_optical                   (total LED power budget)
      0 ≤ p_n ≤ P_max_per_LED                 (per-LED power)
      |t_l|² + |r_l|² ≤ 1,  ∀l               (STAR-RIS energy conservation)
      I_min ≤ I(x,y) ≤ I_max                  (illumination constraints - VLC specific!)
      pos_error_k ≤ ε_max,  ∀k               (positioning accuracy requirement)

where:
  R_sum = Σ_k 0.25·B·log₂(1 + SNR_k/(2πe))
  
  SNR_k = (R_pd · Σ_n p_n · H_total(k,n))² / (σ²_shot + σ²_thermal + σ²_ambient)
  
  f_pos = -Σ_k ||x̂_k - x_k||²   (negative positioning MSE)
  
  x̂_k = RSS-based position estimate using received powers from multiple LEDs
```

### 2.3 RL Components Mapping

#### State Space

| RF State Component | Size | VLC Equivalent | Size | Notes |
|-------------------|------|---------------|------|-------|
| G (BS-RIS channel) | N×L=36 | H_LS (LED-RIS channels) | N_LED×L | Real-valued |
| h_t_total (RIS-user) | M×L=36 | H_SU_t (RIS-user transmitted) | K×L | Real-valued |
| h_r_total (RIS-target) | K×L=27 | H_SU_r (RIS-user reflected) | K×L | Same users, different side |
| W (beamforming) | N×M=16 | p (LED powers) | N_LED | Much smaller |
| Θ_t (T phase matrix) | L×L=81 | t_coefficients | L | Just diagonal elements |
| Θ_r (R phase matrix) | L×L=81 | r_coefficients | L | Just diagonal elements |
| x0 (sensing signal) | N=4 | — | 0 | No separate sensing signal in VLC |
| episode, obj | 2 | user_positions, obj | 3K+1 | Position info for IPAC |
| **Total RF** | **~283** | **Total VLC** | **~N_LED×L + 2KL + N_LED + 2L + 3K + 1** | Depends on config |

**For our default config (N_LED=4, K=3, L=9)**:
- VLC state size ≈ 36 + 27 + 27 + 4 + 9 + 9 + 10 = **122** (much smaller than RF!)

#### Action Space

| RF Action | Size | VLC Action | Size |
|-----------|------|------------|------|
| W real parts | N×M=16 | p (LED powers) | N_LED=4 |
| W imag parts | N×M=16 | — | 0 |
| Θ_t phases | L=9 | t_l amplitudes | L=9 |
| Θ_r phases | L=9 | t_l phases | L=9 |
| x0 real | N=4 | r_l amplitudes | L=9 |
| x0 imag | N=4 | r_l phases | L=9 |
| **Total RF** | **~58** | **Total VLC** | **~40** |

#### Reward Function

```python
# RF Reward (from main.py line 591-653):
reward = -100  # base penalty
obj = (R/R_max) + (P_sum/P_max)
if all_constraints_satisfied:
    reward += 10 * obj

# VLC-IPAC Reward (our adaptation):
reward = -100  # base penalty (same structure)
rate_norm = R_sum / R_max  
pos_norm = max(0, 1 - mean_pos_error / epsilon_max)  # 0 to 1
obj = alpha * rate_norm + (1 - alpha) * pos_norm

if R_k >= R_min for all k:          # rate QoS
    if sum(p) <= P_max_optical:      # power budget
        if all(|t|^2 + |r|^2 <= 1): # STAR-RIS energy
            if illumination_ok:       # VLC-specific
                reward += 10 * obj
```

---

## 3. META-LEARNING ADAPTATION: WHAT CHANGES VS WHAT STAYS

### 3.1 What Stays the Same (Direct Transfer)

1. **MAML structure**: Inner loop (replay_tra) → outer loop (OPT via accumulated replay_val losses)
2. **SAC algorithm**: Actor-critic with entropy regularization, value/target networks
3. **Buffer architecture**: Task-indexed replay buffer with episode/task/timestep organization
4. **Network architecture**: 2-hidden-layer MLPs (though dimensions change)
5. **Training loop structure**: Episodes → Tasks → Timesteps hierarchy
6. **Meta-adaptation phase**: Load meta-trained weights → fine-tune on new task

### 3.2 What Must Change (VLC-Specific)

1. **Channel generation functions**: Replace ALL RF channel functions with VLC Lambertian channel
2. **State/action construction**: Real-valued, different dimensions, VLC-specific observables
3. **Reward function**: Add positioning component, illumination constraint, VLC capacity formula
4. **Task generation**: Vary room dimensions, LED positions, user positions (not fading/Rician)
5. **Action interpretation**: LED powers (real, non-negative) instead of complex beamforming
6. **Constraint checking**: VLC-specific constraints (illumination, eye safety)
7. **Noise model**: Signal-dependent shot noise + thermal + ambient (not constant AWGN)

### 3.3 What Should Be Enhanced (Based on Gemini Paper Techniques)

1. **Neuro-symbolic verification**: After each derivation step, write verification code
2. **Negative prompting for alternatives**: After implementing MAML, explore Reptile/PEARL
3. **Cross-domain insights**: Look for positioning-communication trade-offs unique to VLC
4. **Structured prompt for convergence proof**: Use the rigor-first template

---

## 4. IMPLEMENTATION ROADMAP

### Phase 3A: VLC System Model (Channel + Physics)
- [ ] Implement Lambertian VLC channel gain function
- [ ] Implement STAR-RIS optical element model (amplitude + phase, energy conservation)
- [ ] Implement VLC SINR with proper noise model
- [ ] Implement VLC capacity formula: R = 0.25·B·log₂(1 + SNR/(2πe))
- [ ] Implement RSS-based positioning model
- [ ] **VERIFY**: Channel gains in 10⁻⁶ to 10⁻⁵ range
- [ ] **VERIFY**: Data rates in 100-300 Mbps range

### Phase 3B: RL Environment
- [ ] Define VLC state space (real-valued channels, positions, current allocations)
- [ ] Define VLC action space (LED powers, STAR-RIS T/R coefficients)
- [ ] Implement VLC reward function (rate + positioning + constraint penalties)
- [ ] Implement task generator (vary room dimensions, positions, channel params)
- [ ] **VERIFY**: Positive rewards achievable, meaningful optimization landscape

### Phase 3C: Meta-SAC Algorithm
- [ ] Adapt Networks.py: Correct input/output dimensions for VLC
- [ ] Adapt buffer.py: Same task-indexed structure, VLC state/action sizes
- [ ] Adapt sac_torch.py: replay_tra, replay_val, OPT preserved; dimensions updated
- [ ] Implement meta-training loop (same structure as RF main.py lines 556-682)
- [ ] Implement meta-adaptation loop (same structure as RF main.py lines 747-820)
- [ ] **VERIFY**: Meta-training converges, adaptation is faster than training from scratch

### Phase 3D: Results & Paper
- [ ] Convergence comparison: Meta-SAC vs SAC vs DDPG vs PPO
- [ ] Trade-off curve: Communication rate vs positioning accuracy
- [ ] Impact of STAR-RIS elements on performance
- [ ] Meta-adaptation speed analysis (few-shot performance)
- [ ] Comparison with non-meta-learning baselines
- [ ] Write paper with Claude handling derivations (using structured prompt template)

---

## 5. CURRENT STATE ASSESSMENT

### What We Already Have (from past conversations)
✅ Working VLC Lambertian channel model (validated: gains ~10⁻⁶ to 10⁻⁵)
✅ VLC capacity formula implemented (R = 0.25·B·log₂(1+SNR/(2πe)))
✅ Proper noise model (shot + thermal + ambient)
✅ Meta-learning framework (MAML + SAC) producing 170-180 Mbps
✅ Task generator varying room dimensions and channel conditions
✅ RSS-based positioning (97cm → needs improvement)

### What Needs Enhancement
⚠️ STAR-RIS optical model needs formalization (t_l, r_l coefficients with energy conservation)
⚠️ Positioning accuracy needs improvement (current 97cm too high)
⚠️ Need formal connection between RF paper's problem formulation and our VLC version
⚠️ Need convergence analysis and theoretical grounding
⚠️ Need proper baselines (DDPG, PPO, non-meta SAC) for comparison

### Recommended Next Step
**Start with Phase 3A**: Use the neuro-symbolic loop approach to rigorously derive and verify the complete VLC-STAR-RIS channel model, ensuring every equation is backed by numerical verification against our working baseline.
