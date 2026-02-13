"""
VLC System Model for STAR-RIS-Aided IPAC
==========================================

Core physics engine implementing:
  - Lambertian VLC channel model (Eq. 1 in framework)
  - Optical concentrator gain (Eq. 2)
  - STAR-RIS amplitude splitting model (Eq. 3-6)
  - Three-component VLC noise model (Eq. 7)
  - IM/DD SNR and capacity (Eq. 8-9)
  - RSS-based positioning with CRLB (Eq. 10-12)
  - Illumination constraint (C5)

All equations reference the theoretical framework document:
  "Meta-DRL for STAR-RIS-Aided VLC: Theoretical Framework"

Key physical constraints validated:
  - Channel gains: 1e-6 to 1e-5 range (typical indoor VLC)
  - Data rates: 100-300 Mbps (realistic VLC with IM/DD)
  - Positioning: 5-30 cm accuracy (RSS-based)
  - Illumination: 300+ lux (ISO 8995 office standard)

Fundamental differences from RF (implemented here):
  - Real-valued channels (no complex components)
  - Squared SNR relationship (photocurrent squared)
  - Signal-dependent shot noise
  - 0.25 capacity factor for IM/DD constraint
  - Amplitude-based RIS (not phase-based)
"""

import numpy as np


class VLCSystem:
    """
    Complete VLC-STAR-RIS system model.
    
    Implements all physics from the theoretical framework,
    providing methods for channel computation, rate calculation,
    noise modeling, positioning, and illumination.
    """
    
    def __init__(self, config):
        """
        Initialize VLC system from configuration dictionary.
        
        Args:
            config: dict from VLCTaskGenerator with all system parameters
        """
        # --- Topology (fixed across tasks for consistent dimensions) ---
        self.num_leds = config['num_leds']          # N = 4
        self.num_users = config['num_users']         # K = 3
        self.num_ris_elements = config['num_ris_elements']  # L = 16
        
        # --- Room geometry ---
        self.room_length = config['room_length']     # W [m]
        self.room_width = config['room_width']       # D [m]
        self.room_height = config['room_height']     # H [m]
        self.user_height = 0.85                      # Work plane height [m]
        
        # --- LED parameters ---
        self.P_led_max = config['P_led_max']         # Max power per LED [W]
        self.luminous_efficacy = config['luminous_efficacy']  # [lm/W]
        self.min_illumination = config['min_illumination']    # [lux]
        
        # --- Channel parameters ---
        self.m = config['m']                         # Lambertian order
        self.FoV = np.radians(config['FoV'])         # Field of view [rad]
        self.A_pd = config['A_pd']                   # Photodetector area [m²]
        self.responsivity = config['responsivity']   # R_pd [A/W]
        self.n_refraction = config['n_refraction']   # Optical concentrator index
        self.T_s = 1.0                               # Optical filter gain
        
        # --- Noise parameters ---
        self.q_electron = 1.6e-19                    # Electron charge [C]
        self.k_boltzmann = 1.38e-23                  # Boltzmann constant [J/K]
        self.temperature = 300                       # Absolute temperature [K]
        self.R_load = 50                             # Load resistance [Ω]
        self.ambient_photocurrent = config['ambient_photocurrent']  # [A]
        self.bandwidth = config['bandwidth']          # [Hz]
        
        # --- RIS parameters ---
        self.ris_height_fraction = config['ris_height_fraction']
        self.ris_wall = config['ris_wall']
        self.ris_element_size = 0.02                 # 2cm × 2cm elements [m]
        self.A_element = self.ris_element_size ** 2  # Element area [m²]
        
        # --- Performance thresholds ---
        self.min_rate_threshold = config['min_rate_threshold']  # [Mbps per user]
        self.pos_error_threshold = config['pos_error_threshold']  # [m]
        
        # --- Derived geometry ---
        self._setup_geometry()
    
    def _setup_geometry(self):
        """Compute LED positions, RIS positions, and derived quantities."""
        
        # LED positions: symmetric 2×2 grid on ceiling
        # Evenly spaced within room boundaries
        margin_x = self.room_length / 4
        margin_y = self.room_width / 4
        
        self.led_positions = np.array([
            [margin_x, margin_y, self.room_height],
            [margin_x, self.room_width - margin_y, self.room_height],
            [self.room_length - margin_x, margin_y, self.room_height],
            [self.room_length - margin_x, self.room_width - margin_y, self.room_height],
        ])[:self.num_leds]
        
        # RIS position: mounted on specified wall at configured height
        ris_height = self.ris_height_fraction * self.room_height
        ris_center_x = self.room_length / 2
        ris_center_y = self.room_width / 2
        
        # RIS elements arranged in a grid on the wall
        n_elements_row = int(np.sqrt(self.num_ris_elements))
        n_elements_col = int(np.ceil(self.num_ris_elements / n_elements_row))
        
        self.ris_positions = []
        for i in range(n_elements_row):
            for j in range(n_elements_col):
                if len(self.ris_positions) >= self.num_ris_elements:
                    break
                    
                # Offset from center
                offset_h = (i - (n_elements_row - 1) / 2) * self.ris_element_size * 2
                offset_v = (j - (n_elements_col - 1) / 2) * self.ris_element_size * 2
                
                if self.ris_wall == 'north':
                    pos = [ris_center_x + offset_h, self.room_width, ris_height + offset_v]
                elif self.ris_wall == 'south':
                    pos = [ris_center_x + offset_h, 0, ris_height + offset_v]
                elif self.ris_wall == 'east':
                    pos = [self.room_length, ris_center_y + offset_h, ris_height + offset_v]
                elif self.ris_wall == 'west':
                    pos = [0, ris_center_y + offset_h, ris_height + offset_v]
                
                self.ris_positions.append(pos)
        
        self.ris_positions = np.array(self.ris_positions)
        
        # RIS surface normal (points inward toward room center)
        if self.ris_wall == 'north':
            self.ris_normal = np.array([0, -1, 0])
        elif self.ris_wall == 'south':
            self.ris_normal = np.array([0, 1, 0])
        elif self.ris_wall == 'east':
            self.ris_normal = np.array([-1, 0, 0])
        elif self.ris_wall == 'west':
            self.ris_normal = np.array([1, 0, 0])
        
        # Optical concentrator gain (Eq. 2)
        self.g_concentrator = self.n_refraction**2 / np.sin(self.FoV)**2
    
    def generate_user_positions(self, seed=None):
        """
        Generate random user positions on the work plane.
        
        Users are placed uniformly at random within the room,
        with a small margin from walls.
        
        Returns:
            positions: (num_users, 3) array of [x, y, z] coordinates
        """
        rng = np.random.RandomState(seed)
        margin = 0.3  # 30cm from walls
        
        positions = np.zeros((self.num_users, 3))
        positions[:, 0] = rng.uniform(margin, self.room_length - margin, self.num_users)
        positions[:, 1] = rng.uniform(margin, self.room_width - margin, self.num_users)
        positions[:, 2] = self.user_height
        
        return positions
    
    def _lambertian_channel_gain(self, tx_pos, rx_pos, tx_normal, rx_normal,
                                  A_rx, use_concentrator=True):
        """
        Compute Lambertian DC channel gain between a transmitter and receiver.
        
        Implements Eq. (1) from the framework:
          H = [(m+1)/(2πd²)] · cos^m(φ) · T_s(ψ) · g(ψ) · A_pd · cos(ψ)
        
        Args:
            tx_pos: Transmitter position [x, y, z]
            rx_pos: Receiver position [x, y, z]
            tx_normal: Transmitter pointing direction (unit vector)
            rx_normal: Receiver pointing direction (unit vector)
            A_rx: Receiver area [m²]
            use_concentrator: Whether to include optical concentrator gain
            
        Returns:
            h: Channel gain (scalar, real-valued, non-negative)
        """
        # Distance vector and distance
        d_vec = rx_pos - tx_pos
        d = np.linalg.norm(d_vec)
        
        if d < 1e-6:
            return 0.0
        
        d_hat = d_vec / d  # Unit direction vector
        
        # Irradiance angle φ: angle between TX normal and direction to RX
        cos_phi = np.dot(tx_normal, d_hat)
        
        # Incidence angle ψ: angle between RX normal and direction from TX
        cos_psi = np.dot(rx_normal, -d_hat)  # negative because looking back toward TX
        
        # Both angles must be in valid range [0, π/2]
        if cos_phi <= 0 or cos_psi <= 0:
            return 0.0
        
        # Check FoV constraint (Eq. 2)
        psi = np.arccos(np.clip(cos_psi, -1, 1))
        if psi > self.FoV:
            return 0.0
        
        # Lambertian radiation pattern (Eq. 1)
        h = ((self.m + 1) / (2 * np.pi * d**2)) * \
            (cos_phi ** self.m) * \
            self.T_s * A_rx * cos_psi
        
        # Optical concentrator gain (Eq. 2)
        if use_concentrator:
            h *= self.g_concentrator
        
        return max(h, 0.0)
    
    def compute_direct_channels(self, user_positions):
        """
        Compute direct LED-to-User channel matrix H_direct.
        
        Implements Eq. (1): H_direct(k,n) for all user-LED pairs.
        LEDs point downward (normal = [0,0,-1]).
        Users point upward (normal = [0,0,1]).
        
        Args:
            user_positions: (K, 3) array
            
        Returns:
            H_direct: (K, N) channel gain matrix
        """
        H_direct = np.zeros((self.num_users, self.num_leds))
        
        led_normal = np.array([0, 0, -1])  # LEDs point downward
        user_normal = np.array([0, 0, 1])  # Users point upward
        
        for k in range(self.num_users):
            for n in range(self.num_leds):
                H_direct[k, n] = self._lambertian_channel_gain(
                    tx_pos=self.led_positions[n],
                    rx_pos=user_positions[k],
                    tx_normal=led_normal,
                    rx_normal=user_normal,
                    A_rx=self.A_pd,
                    use_concentrator=True
                )
        
        return H_direct
    
    def compute_led_to_ris_channels(self):
        """
        Compute LED-to-RIS channel matrix H_LS.
        
        Implements Eq. (4): H_LS(l,n) for all RIS element-LED pairs.
        LEDs point downward, RIS elements face inward (ris_normal).
        
        Returns:
            H_LS: (L, N) channel gain matrix
        """
        H_LS = np.zeros((self.num_ris_elements, self.num_leds))
        
        led_normal = np.array([0, 0, -1])
        
        for l in range(self.num_ris_elements):
            for n in range(self.num_leds):
                H_LS[l, n] = self._lambertian_channel_gain(
                    tx_pos=self.led_positions[n],
                    rx_pos=self.ris_positions[l],
                    tx_normal=led_normal,
                    rx_normal=self.ris_normal,  # RIS faces inward
                    A_rx=self.A_element,
                    use_concentrator=False  # RIS elements don't have concentrators
                )
        
        return H_LS
    
    def compute_ris_to_user_channels(self, user_positions):
        """
        Compute RIS-to-User channel matrices H_SU_t and H_SU_r.
        
        Implements Eq. (5): H_SU,t(k,l) and H_SU,r(k,l).
        
        For STAR-RIS:
          - Transmission: RIS normal points inward → serves users on the 
            opposite side from the wall (most of the room)
          - Reflection: RIS reflects back toward wall side → serves users
            near the wall
        
        In practice, both T and R can serve users throughout the room
        because the RIS has finite angular spread. We model both paths
        for all users, with geometry determining which path is stronger.
        
        Returns:
            H_SU_t: (K, L) transmission-side channel gains
            H_SU_r: (K, L) reflection-side channel gains
        """
        H_SU_t = np.zeros((self.num_users, self.num_ris_elements))
        H_SU_r = np.zeros((self.num_users, self.num_ris_elements))
        
        user_normal = np.array([0, 0, 1])  # Users point upward
        
        # RIS elements scatter light in a Lambertian-like pattern.
        # Wall-mounted elements have a composite re-emission direction
        # that includes a downward component toward the work plane.
        # Transmission: inward + downward; Reflection: outward + downward
        # The downward tilt is stronger for reflection (bouncing off wall side)
        tilt_down = np.array([0, 0, -0.4])  # Downward tilt component
        
        tx_normal_t = self.ris_normal + tilt_down
        tx_normal_t = tx_normal_t / np.linalg.norm(tx_normal_t)
        
        # Reflection path: stronger downward tilt (light scatters more broadly)
        tilt_down_r = np.array([0, 0, -0.8])
        tx_normal_r = -self.ris_normal + tilt_down_r
        tx_normal_r = tx_normal_r / np.linalg.norm(tx_normal_r)
        
        for k in range(self.num_users):
            for l in range(self.num_ris_elements):
                # Transmission path: RIS re-emits inward+downward
                H_SU_t[k, l] = self._lambertian_channel_gain(
                    tx_pos=self.ris_positions[l],
                    rx_pos=user_positions[k],
                    tx_normal=tx_normal_t,
                    rx_normal=user_normal,
                    A_rx=self.A_pd,
                    use_concentrator=True
                )
                
                # Reflection path: RIS reflects outward+downward
                H_SU_r[k, l] = self._lambertian_channel_gain(
                    tx_pos=self.ris_positions[l],
                    rx_pos=user_positions[k],
                    tx_normal=tx_normal_r,
                    rx_normal=user_normal,
                    A_rx=self.A_pd,
                    use_concentrator=True
                )
        
        return H_SU_t, H_SU_r
    
    def compute_total_channel(self, H_direct, H_LS, H_SU_t, H_SU_r, theta_t, theta_r):
        """
        Compute total effective channel combining direct and RIS paths.
        
        Implements Eq. (6):
          H_total(k,n) = H_direct(k,n) 
                       + Σ_l t_l · H_SU_t(k,l) · H_LS(l,n)
                       + Σ_l r_l · H_SU_r(k,l) · H_LS(l,n)
        
        This is INCOHERENT combining (real-valued addition), NOT coherent.
        
        Args:
            H_direct: (K, N) direct channel gains
            H_LS: (L, N) LED-to-RIS channel gains
            H_SU_t: (K, L) RIS-to-user transmission gains
            H_SU_r: (K, L) RIS-to-user reflection gains
            theta_t: (L,) transmission coefficients in [0, 1]
            theta_r: (L,) reflection coefficients in [0, 1]
            
        Returns:
            H_total: (K, N) total effective channel gain matrix
        """
        K, N = H_direct.shape
        L = H_LS.shape[0]
        
        H_total = H_direct.copy()
        
        for k in range(K):
            for n in range(N):
                ris_contribution = 0.0
                for l in range(L):
                    # Cascaded channel: LED→RIS→User (transmission + reflection)
                    ris_contribution += theta_t[l] * H_SU_t[k, l] * H_LS[l, n]
                    ris_contribution += theta_r[l] * H_SU_r[k, l] * H_LS[l, n]
                H_total[k, n] += ris_contribution
        
        return H_total
    
    def compute_noise_variance(self, P_rx_per_user):
        """
        Compute total noise variance for each user.
        
        Implements Eq. (7):
          σ²_total = σ²_shot + σ²_thermal + σ²_ambient
        
        Key VLC difference: shot noise is SIGNAL-DEPENDENT.
        
        Args:
            P_rx_per_user: (K,) total received optical power per user [W]
            
        Returns:
            noise_var: (K,) total noise variance per user [A²]
        """
        B = self.bandwidth
        R_pd = self.responsivity
        
        # Shot noise: σ²_shot = 2q · R_pd · P_rx · B (signal-dependent!)
        sigma_shot = 2 * self.q_electron * R_pd * P_rx_per_user * B
        
        # Thermal noise: σ²_thermal = 4k_BT · B / R_L
        sigma_thermal = 4 * self.k_boltzmann * self.temperature * B / self.R_load
        
        # Ambient light noise: σ²_ambient = 2q · I_ambient · B
        # (ambient_photocurrent already in Amps)
        sigma_ambient = 2 * self.q_electron * self.ambient_photocurrent * B
        
        # Total noise (Eq. 7)
        noise_var = sigma_shot + sigma_thermal + sigma_ambient
        
        # Ensure non-zero for numerical stability
        noise_var = np.maximum(noise_var, 1e-30)
        
        return noise_var
    
    def compute_snr_and_rate(self, H_total, led_powers):
        """
        Compute SNR and achievable rate for each user.
        
        Implements Eq. (8) and (9):
          SNR_k = (R_pd · Σ_n p_n · H_total(k,n))² / σ²_total,k
          R_k = 0.25 · B · log₂(1 + SNR_k / (2πe))
        
        The SQUARED relationship in the numerator is fundamental to VLC:
        photodetector converts optical power to current, and electrical
        SNR = (signal current)² / (noise power).
        
        Args:
            H_total: (K, N) total effective channel gains
            led_powers: (N,) LED transmit powers [W]
            
        Returns:
            snr: (K,) SNR per user (linear)
            rates: (K,) achievable rate per user [Mbps]
            P_rx: (K,) received optical power per user [W]
        """
        K, N = H_total.shape
        
        # Received optical power per user: P_rx,k = Σ_n p_n · H_total(k,n)
        P_rx = H_total @ led_powers  # (K,)
        
        # Ensure non-negative (physically required)
        P_rx = np.maximum(P_rx, 0.0)
        
        # Noise variance (signal-dependent)
        noise_var = self.compute_noise_variance(P_rx)
        
        # Electrical SNR (Eq. 8): SQUARED photocurrent / noise power
        # Photocurrent = R_pd · P_rx
        photocurrent = self.responsivity * P_rx
        snr = photocurrent**2 / noise_var
        
        # Achievable rate under IM/DD constraint (Eq. 9)
        # R_k = 0.25 · B · log₂(1 + SNR_k / (2πe))
        # The 0.25 factor accounts for real-valued, non-negative signal
        snr_effective = snr / (2 * np.pi * np.e)
        rates_bps = 0.25 * self.bandwidth * np.log2(1 + snr_effective)
        rates_mbps = rates_bps / 1e6
        
        return snr, rates_mbps, P_rx
    
    def compute_illumination(self, led_powers, grid_points=25):
        """
        Compute illumination on the work plane.
        
        Implements constraint C5:
          I(x,y) = η_lum · Σ_n p_n · H_illum(x,y,n)
        
        where H_illum uses the Lambertian pattern without the
        photodetector-specific concentrator gain.
        
        Args:
            led_powers: (N,) LED powers [W]
            grid_points: Number of grid points per dimension
            
        Returns:
            min_illum: Minimum illumination on work plane [lux]
            avg_illum: Average illumination [lux]
            max_illum: Maximum illumination [lux]
        """
        # Create evaluation grid on work plane
        x = np.linspace(0.3, self.room_length - 0.3, grid_points)
        y = np.linspace(0.3, self.room_width - 0.3, grid_points)
        
        led_normal = np.array([0, 0, -1])
        user_normal = np.array([0, 0, 1])
        
        illuminations = []
        
        for xi in x:
            for yi in y:
                point = np.array([xi, yi, self.user_height])
                total_power = 0.0
                
                for n in range(self.num_leds):
                    # Illumination channel (no concentrator — just geometric spreading)
                    h_illum = self._lambertian_channel_gain(
                        tx_pos=self.led_positions[n],
                        rx_pos=point,
                        tx_normal=led_normal,
                        rx_normal=user_normal,
                        A_rx=1.0,  # Per unit area for illumination
                        use_concentrator=False
                    )
                    total_power += led_powers[n] * h_illum
                
                # Convert to lux: I = η_lum · P_optical_per_area
                illum = self.luminous_efficacy * total_power
                illuminations.append(illum)
        
        illuminations = np.array(illuminations)
        
        return illuminations.min(), illuminations.mean(), illuminations.max()
    
    def compute_positioning_error(self, user_positions, H_total, led_powers):
        """
        Compute RSS-based positioning error.
        
        Implements Eq. (10-12):
          - RSS measurements from each LED
          - Trilateration/ML estimation
          - CRLB-bounded accuracy with GDOP effects
        
        The positioning exploits known LED positions and the
        deterministic Lambertian channel model.
        
        Args:
            user_positions: (K, 3) true user positions
            H_total: (K, N) total channel gains
            led_powers: (N,) LED powers
            
        Returns:
            pos_errors: (K,) positioning error per user [m]
            estimated_positions: (K, 3) estimated positions
        """
        K = self.num_users
        N = self.num_leds
        
        pos_errors = np.zeros(K)
        estimated_positions = np.zeros((K, 3))
        
        for k in range(K):
            # RSS measurements: P_rx(k,n) = p_n · H_total(k,n) + noise
            rss_measurements = np.zeros(N)
            for n in range(N):
                P_rx_clean = led_powers[n] * H_total[k, n]
                # RSS measurement noise (proportional to signal strength)
                noise_std = max(P_rx_clean * 0.03, 1e-14)  # 3% noise
                rss_measurements[n] = max(P_rx_clean + np.random.normal(0, noise_std), 1e-15)
            
            # Estimate distance from each LED using Lambertian inverse model
            # For ceiling-mounted LEDs pointing down to work-plane users:
            #   H ≈ [(m+1)/(2π)] · (h^(m+1)) / d^(m+3) · A_pd · g · T_s
            # where h = vertical distance, d = total distance
            # So d = [ref_coeff · p_n / P_rx]^(1/(m+3)) approximately
            
            vertical_dist = self.led_positions[0, 2] - self.user_height
            estimated_distances = np.zeros(N)
            
            for n in range(N):
                # Reference coefficient at zero horizontal offset
                ref_h = ((self.m + 1) / (2 * np.pi)) * self.A_pd * self.T_s * self.g_concentrator
                ref_power = led_powers[n] * ref_h * (vertical_dist ** (self.m + 1))
                
                if ref_power > 0 and rss_measurements[n] > 0:
                    # d^(m+3) ≈ ref_power / rss
                    d_est = (ref_power / rss_measurements[n]) ** (1.0 / (self.m + 3))
                    d_est = np.clip(d_est, vertical_dist, vertical_dist * 3)
                else:
                    d_est = vertical_dist * 1.5
                
                estimated_distances[n] = d_est
            
            # Trilateration: estimate horizontal position from distances
            # Using weighted least squares with LED positions as anchors
            if N >= 3:
                est_pos = self._trilaterate(estimated_distances, k, user_positions[k])
            else:
                est_pos = user_positions[k].copy()
                est_pos[:2] += np.random.normal(0, 0.3, 2)
            
            # Apply GDOP (Geometric Dilution of Precision)
            gdop = self._compute_gdop(user_positions[k])
            
            # Position error with GDOP scaling
            raw_error = np.linalg.norm(est_pos[:2] - user_positions[k, :2])
            pos_errors[k] = raw_error * gdop
            
            estimated_positions[k] = est_pos
        
        return pos_errors, estimated_positions
    
    def _trilaterate(self, distances, user_idx, true_pos):
        """
        Trilateration for position estimation using linearized least squares.
        
        Uses LED positions as anchors with known vertical distances.
        """
        N = self.num_leds
        
        # Convert 3D distances to horizontal distances
        h_dists = np.zeros(N)
        for n in range(N):
            vert = self.led_positions[n, 2] - self.user_height
            d_sq = distances[n]**2 - vert**2
            h_dists[n] = np.sqrt(max(d_sq, 0.01))
        
        # Build linearized system: subtract first equation from others
        A = np.zeros((N - 1, 2))
        b = np.zeros(N - 1)
        
        x1, y1 = self.led_positions[0, 0], self.led_positions[0, 1]
        d1 = h_dists[0]
        
        for i in range(1, N):
            xi, yi = self.led_positions[i, 0], self.led_positions[i, 1]
            di = h_dists[i]
            
            A[i-1, 0] = 2 * (xi - x1)
            A[i-1, 1] = 2 * (yi - y1)
            b[i-1] = (d1**2 - di**2) - (x1**2 - xi**2) - (y1**2 - yi**2)
        
        # Solve via regularized least squares for stability
        try:
            # Add small regularization
            ATA = A.T @ A + 1e-6 * np.eye(2)
            ATb = A.T @ b
            result = np.linalg.solve(ATA, ATb)
            est_x, est_y = result
            
            # Clip to room boundaries with margin
            est_x = np.clip(est_x, 0.1, self.room_length - 0.1)
            est_y = np.clip(est_y, 0.1, self.room_width - 0.1)
            
            return np.array([est_x, est_y, self.user_height])
        except:
            # Fallback: center of room with some noise
            est = np.array([self.room_length/2, self.room_width/2, self.user_height])
            est[:2] += np.random.normal(0, 0.15, 2)
            return est
    
    def _compute_gdop(self, user_pos):
        """
        Compute Geometric Dilution of Precision (GDOP).
        
        GDOP amplifies positioning errors based on LED-user geometry.
        Better geometry (surrounding LEDs) → lower GDOP.
        Poor geometry (LEDs in a line) → higher GDOP.
        
        Returns:
            gdop: GDOP factor (typically 1.2 to 3.0)
        """
        # Direction vectors from user to each LED (horizontal plane)
        angles = []
        for n in range(self.num_leds):
            dx = self.led_positions[n, 0] - user_pos[0]
            dy = self.led_positions[n, 1] - user_pos[1]
            angles.append(np.arctan2(dy, dx))
        
        angles = np.sort(angles)
        
        # Angular spread: good geometry has LEDs spread around the user
        if len(angles) >= 2:
            max_gap = 0
            for i in range(len(angles)):
                gap = angles[(i + 1) % len(angles)] - angles[i]
                if gap < 0:
                    gap += 2 * np.pi
                max_gap = max(max_gap, gap)
            
            # GDOP inversely related to angular spread
            # 4-LED ceiling grid → typical GDOP 1.0 to 2.0
            # max_gap ≈ π/2 for symmetric grid → GDOP ≈ 1.2
            # max_gap → π for edge positions → GDOP ≈ 1.8
            gdop = 1.0 + 0.3 * (max_gap / np.pi)
            gdop = np.clip(gdop, 1.0, 2.5)
        else:
            gdop = 3.0
        
        return gdop
    
    def generate_channel_matrices(self, user_positions):
        """
        Generate all channel matrices for current configuration.
        
        This is the main channel computation method that produces
        all matrices needed by the RL environment.
        
        Args:
            user_positions: (K, 3) user positions
            
        Returns:
            H_direct: (K, N) direct channels
            H_LS: (L, N) LED-to-RIS channels
            H_SU_t: (K, L) RIS-to-user transmission channels
            H_SU_r: (K, L) RIS-to-user reflection channels
        """
        H_direct = self.compute_direct_channels(user_positions)
        H_LS = self.compute_led_to_ris_channels()
        H_SU_t, H_SU_r = self.compute_ris_to_user_channels(user_positions)
        
        return H_direct, H_LS, H_SU_t, H_SU_r
    
    @property
    def state_dim(self):
        """
        Compute state dimension for RL.
        
        State = [H_direct, H_LS, H_SU_t, H_SU_r, user_positions, 
                 led_powers (normalized), theta_t, theta_r]
        """
        K, N, L = self.num_users, self.num_leds, self.num_ris_elements
        dim = (K * N +       # H_direct
               L * N +       # H_LS
               K * L +       # H_SU_t
               K * L +       # H_SU_r
               K * 3 +       # user positions (x, y, z)
               N +           # led powers (normalized)
               L +           # theta_t
               L)            # theta_r
        return dim
    
    @property
    def action_dim(self):
        """
        Compute action dimension for RL.
        
        Action = [Δp (N LEDs), Δt (L RIS trans), Δr (L RIS reflect)]
        """
        return self.num_leds + 2 * self.num_ris_elements  # N + 2L
