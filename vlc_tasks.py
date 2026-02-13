"""
VLC Task Generator for Meta-Learning
=====================================

Generates diverse VLC-IPAC scenarios for meta-training by varying:
  - Room geometry (dimensions, LED positions)
  - Channel conditions (Lambertian order, FoV, ambient light)
  - Photodetector properties (area, responsivity)
  - Performance requirements (rate threshold, positioning accuracy)

CRITICAL CONSTRAINT: num_leds, num_users, num_ris_elements must remain
FIXED across all tasks to maintain consistent state/action dimensions.
We vary the physics (room size, channel quality, noise) not the topology.

This follows the RF task generation pattern where different Rician K-factors
and antenna configurations define different tasks.
"""

import numpy as np


class VLCTaskGenerator:
    """
    Generate diverse VLC-IPAC task configurations for meta-training.
    
    Each task is a different VLC scenario with fixed topology but
    varying physical conditions. This creates a task distribution
    p(T) over which the meta-learner optimizes.
    """
    
    # Fixed topology (determines network dimensions)
    FIXED_NUM_LEDS = 4
    FIXED_NUM_USERS = 3
    FIXED_NUM_RIS = 16
    
    def __init__(self, seed=None):
        self.rng = np.random.RandomState(seed)
    
    def generate_task(self, task_id=None):
        """
        Generate a single VLC task configuration.
        
        Uses task_id as seed for reproducibility (same task_id = same config).
        If task_id is None, generates randomly.
        
        Returns:
            dict: Complete VLC system configuration
        """
        if task_id is not None:
            rng = np.random.RandomState(task_id)
        else:
            rng = self.rng
        
        config = {
            # --- Fixed topology ---
            'num_leds': self.FIXED_NUM_LEDS,
            'num_users': self.FIXED_NUM_USERS,
            'num_ris_elements': self.FIXED_NUM_RIS,
            
            # --- Room geometry (varied) ---
            'room_length': rng.uniform(4.0, 8.0),
            'room_width': rng.uniform(4.0, 8.0),
            'room_height': rng.uniform(2.5, 4.0),
            
            # --- LED parameters ---
            'P_led_max': rng.uniform(10.0, 20.0),    # Max LED power [W]
            'luminous_efficacy': rng.uniform(200, 300),  # [lm/W]
            'min_illumination': 300.0,                    # [lux] - fixed standard
            
            # --- Channel parameters (varied) ---
            'm': rng.choice([1, 2, 3]),                  # Lambertian order
            'FoV': rng.uniform(60, 100),                  # Field of view [deg]
            'A_pd': rng.uniform(0.5e-4, 2.0e-4),         # PD area [m²]
            'responsivity': rng.uniform(0.4, 0.6),        # [A/W]
            'n_refraction': 1.5,                          # Optical concentrator
            
            # --- Noise parameters ---
            'ambient_photocurrent': rng.uniform(1e-6, 1e-5),  # [A]
            'bandwidth': rng.uniform(15e6, 30e6),              # [Hz]
            
            # --- RIS parameters ---
            'ris_height_fraction': rng.uniform(0.4, 0.7),  # RIS height as fraction of room
            'ris_wall': rng.choice(['north', 'south', 'east', 'west']),
            
            # --- Performance thresholds ---
            'min_rate_threshold': rng.uniform(3.0, 10.0),   # [Mbps per user]
            'pos_error_threshold': rng.uniform(0.03, 0.10),  # [m]
        }
        
        return config
    
    def generate_task_batch(self, num_tasks, start_id=0):
        """Generate a batch of diverse tasks for one meta-episode."""
        return [self.generate_task(task_id=start_id + i) for i in range(num_tasks)]
    
    def generate_adaptation_task(self, difficulty='medium'):
        """
        Generate a task for adaptation testing.
        
        Creates scenarios of known difficulty for evaluating
        how quickly the meta-learned agent can adapt.
        
        Args:
            difficulty: 'easy', 'medium', 'hard'
        """
        config = {
            'num_leds': self.FIXED_NUM_LEDS,
            'num_users': self.FIXED_NUM_USERS,
            'num_ris_elements': self.FIXED_NUM_RIS,
            'luminous_efficacy': 250,
            'min_illumination': 300.0,
            'n_refraction': 1.5,
        }
        
        if difficulty == 'easy':
            config.update({
                'room_length': 4.0, 'room_width': 4.0, 'room_height': 2.5,
                'P_led_max': 20.0,
                'm': 1, 'FoV': 90, 'A_pd': 1.5e-4, 'responsivity': 0.55,
                'ambient_photocurrent': 2e-6, 'bandwidth': 25e6,
                'ris_height_fraction': 0.5, 'ris_wall': 'north',
                'min_rate_threshold': 3.0, 'pos_error_threshold': 0.10,
            })
        elif difficulty == 'medium':
            config.update({
                'room_length': 6.0, 'room_width': 5.0, 'room_height': 3.0,
                'P_led_max': 15.0,
                'm': 2, 'FoV': 75, 'A_pd': 1.0e-4, 'responsivity': 0.5,
                'ambient_photocurrent': 5e-6, 'bandwidth': 20e6,
                'ris_height_fraction': 0.5, 'ris_wall': 'east',
                'min_rate_threshold': 5.0, 'pos_error_threshold': 0.05,
            })
        elif difficulty == 'hard':
            config.update({
                'room_length': 8.0, 'room_width': 7.0, 'room_height': 4.0,
                'P_led_max': 10.0,
                'm': 3, 'FoV': 65, 'A_pd': 0.5e-4, 'responsivity': 0.4,
                'ambient_photocurrent': 1e-5, 'bandwidth': 15e6,
                'ris_height_fraction': 0.6, 'ris_wall': 'south',
                'min_rate_threshold': 8.0, 'pos_error_threshold': 0.03,
            })
        
        return config
