import numpy as np

def compute_trap_force(R, config):
    return -config['k_trap'] * R

def compute_wca_force(R, config):
    if not config.get('use_wca', False):
        return np.zeros_like(R)

    N = config['N']
    sigma = config['sigma']
    epsilon = config['epsilon']
    # cutoff = 2^(1/6) * sigma
    cutoff = 1.12246 * sigma
    cutoff_sq = cutoff**2
    
    F_total = np.zeros_like(R)

    dr_vec = R[:, np.newaxis, :] - R[np.newaxis, :, :]
    dr_sq = np.sum(dr_vec**2, axis=2)
    
    # Avoid error from self interaction
    np.fill_diagonal(dr_sq, np.inf)
    
    mask = dr_sq < cutoff_sq
    
    if np.any(mask):
        r2 = dr_sq[mask]
    
        sig2_r2 = (sigma**2) / r2
        sig6_r6 = sig2_r2**3
        sig12_r12 = sig6_r6**2

        term = (24 * epsilon / r2) * (2 * sig12_r12 - sig6_r6)
        term = np.minimum(term, 1000.0)
        
        force_contributions = dr_vec[mask] * term[:, np.newaxis]
        
        i_indices, _ = np.nonzero(mask)
        np.add.at(F_total, i_indices, force_contributions)
        
    return F_total

def compute_total_force(R, config):
    F_trap = compute_trap_force(R, config)
    F_wca = compute_wca_force(R, config)
    return F_trap + F_wca

def baoab_step(R, V, F, dt, config):
    # BAOAB integrator for underdamped langevin dynamics
    gamma = config['gamma']
    mass = config['mass']
    kBT = config['kBT']
    L = config['L']
    
    c1 = np.exp(-gamma * dt / mass)
    c2 = np.sqrt(kBT * (1 - c1**2) / mass)
    
    # B: Velocity update (half step)
    V_half = V + (0.5 * dt / mass) * F
    # A: Position update (half step)
    R_new = R + (0.5 * dt) * V_half
    
    # O: Ornstein-Uhlenbeck (friction/noise)
    dW = np.random.normal(0.0, 1.0, size=V.shape)
    V_tilde = c1 * V_half + c2 * dW
    
    # A: Position update (half step)
    R_final = R_new + (0.5 * dt) * V_tilde
    # Periodic Boundary Conditions
    R_final = R_final - L * np.round(R_final / L)
    
    return R_final, V_tilde

def euler_maruyama_step(R, F, dt, config):
    # Euler maruyama integrator for overdamped langevin dynamics
    gamma = config['gamma']
    kBT = config['kBT']
    L = config['L']
    
    noise_scale = np.sqrt(2 * (kBT / gamma) * dt)
    drift = (F / gamma) * dt
    noise = np.random.normal(0.0, 1.0, size=R.shape) * noise_scale
    
    R_new = R + drift + noise
    # Periodic Boundary Conditions
    R_new = R_new - L * np.round(R_new / L)
    
    return R_new
