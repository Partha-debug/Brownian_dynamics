# File contains all Configurations for the simulation
import numpy as np
import os

# System config
CONFIG = {
    'N': 30,           # Number of particles
    'dim': 2,          # Dimensions 
    'rho': 0.1,        # Number density (to calculate box size L)
    'mass': 1.0,       # Mass
    'kBT': 1.0,        # Temp
    'gamma': 2.0,      # Friction coff
    'k_trap': 0.5,     # Force constant of harmonic trap
    'use_wca': True,     # Particle collisions ON/OFF
    'sigma': 1,      # Particle Diameter (for wca)
    'epsilon': 1,    # Strength of repulsive (in wca)
    'integrator_type': 'underdamped',  # 'underdamped' (BAOAB) or 'overdamped' (Euler maruyama)
}

# Sim settings
SIM_SETTINGS = {
    'dt': 0.0005,           # Time step
    'n_steps': 100000,     # Total simulation steps
    'n_save': 50,           # Save frame every N steps
}

int_tag = 'ud' if CONFIG['integrator_type'] == 'underdamped' else 'od'
wca_tag = 'wca' if CONFIG['use_wca'] else 'nowca'

# File saving
PLOT_CONFIG = {
    'base_dir': f"output_{int_tag}_{wca_tag}",
    'data_subdir': 'trajectories',
    'fig_subdir': 'figures',
    'show_simbox': True,    # Draw the boundary box ON/OFF
    'plot_radius': 0.5,   # Visual radius (sigma/2 is actual radius)
    'particle_color': 'green',
    'box_color': 'black',
    'fps': 30,         # Frames per second for GIF
    'interval': 30,      # Milliseconds between frames in matplotlib
    'skip': 1    # Save frame of every 'skip'th step for the animation
}

CONFIG['L'] = np.sqrt(CONFIG['N'] / CONFIG['rho']) # Box length

# Output paths
DATA_DIR = os.path.join(PLOT_CONFIG['base_dir'], PLOT_CONFIG['data_subdir'])
FIG_DIR = os.path.join(PLOT_CONFIG['base_dir'], PLOT_CONFIG['fig_subdir'])

# Making Dirs
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
