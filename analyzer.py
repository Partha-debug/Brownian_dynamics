import numpy as np
import csv
import os

def calculate_msd(R_traj, dt, n_save):
    n_frames, N, dim = R_traj.shape
    max_tau = n_frames - 1
    msd = np.zeros(max_tau)
    time_steps = np.arange(1, max_tau + 1) * n_save * dt

    for tau in range(1, max_tau + 1):
        # Calculating displacement for lag time tau
        delta = R_traj[tau:] - R_traj[:-tau]
        sq_dist = np.sum(delta**2, axis=2)
        msd[tau-1] = np.mean(sq_dist)
        
    return time_steps, msd

def calculate_rdf(R_traj, config):
    if not config.get('use_wca', False):
        return None, None

    N = config['N']
    L = config['L']
    rho = N / (L**2)
    
    # Using last 20% of frames for RDF 
    n_frames = R_traj.shape[0]
    start_frame = int(n_frames * 0.8)
    R_equil = R_traj[start_frame:]
    
    n_bins = 100
    r_max = L / 2
    dr = r_max / n_bins
    rdf = np.zeros(n_bins)
    r = np.linspace(dr/2, r_max - dr/2, n_bins)
    
    for R in R_equil:
        # Distance matrix
        dr_vec = R[:, np.newaxis, :] - R[np.newaxis, :, :]
        # Periodic boundary conditions
        dr_vec = dr_vec - L * np.round(dr_vec / L)
        dr_sq = np.sum(dr_vec**2, axis=2)
        dists = np.sqrt(dr_sq)
        
        # Avoid error from self interaction
        np.fill_diagonal(dists, np.inf)
        
        # Build histogram
        hist, _ = np.histogram(dists, bins=n_bins, range=(0, r_max))
        rdf += hist
        
    # Normalize
    n_samples = R_equil.shape[0]
    shell_areas = 2 * np.pi * r * dr
    norm_factor = n_samples * N * rho * shell_areas
    rdf = rdf / norm_factor
    
    return r, rdf

def save_to_csv(filename, data, headers):
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(data)


# TODO: Add a function to calculate velocity autocorrelation.