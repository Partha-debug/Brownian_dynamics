import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import animation
import os

def plot_potential_previews(config, save_dir):
    L = config['L']
    k = config['k_trap']
    limit = L / 2
    
    x = np.linspace(-limit, limit, 100)
    y = np.linspace(-limit, limit, 100)
    X, Y = np.meshgrid(x, y)
    
    U_grid = 0.5 * k * (X**2 + Y**2)
    U_slice = 0.5 * k * x**2
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    im = axes[0].contourf(X, Y, U_grid, levels=50, cmap='viridis')
    fig.colorbar(im, ax=axes[0], label='Potential Energy $U(x,y)$')
    axes[0].set_title("Harmonic Trap: Heatmap")
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    axes[0].set_aspect('equal')
    
    axes[1].plot(x, U_slice, lw=2, color='navy')
    axes[1].set_title("Harmonic Trap: 1D Cross-Section (y=0)")
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('Energy $U(x)$')
    axes[1].grid(True, alpha=0.3)
    
    fn_trap = os.path.join(save_dir, 'Potential_Harmonic.png')
    plt.savefig(fn_trap)
    plt.close()
    
    if config['use_wca']:
        sigma = config['sigma']
        epsilon = config['epsilon']
        cutoff = 1.12246 * sigma
        
        r = np.linspace(0.85 * sigma, 1.5 * sigma, 200)
        U_wca = np.zeros_like(r)
        mask = r < cutoff
        
        r_cut = r[mask]
        sr6 = (sigma / r_cut)**6
        sr12 = sr6**2
        U_wca[mask] = 4 * epsilon * (sr12 - sr6) + epsilon
        
        plt.figure(figsize=(6, 5))
        plt.plot(r, U_wca, lw=2, color='crimson', label='WCA Potential')
        plt.axvline(x=sigma, color='gray', linestyle='--', alpha=0.5, label='Diameter ($\sigma$)')
        plt.axvline(x=cutoff, color='black', linestyle=':', alpha=0.5, label='Cutoff ($2^{1/6}\sigma$)')
        
        plt.ylim(-0.5 * epsilon, 3.0 * epsilon)
        plt.xlabel('Distance $r$')
        plt.ylabel('Potential Energy $U(r)$')
        plt.title('WCA Interaction (Hard Spheres)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        fn_wca = os.path.join(save_dir, 'Potential_WCA.png')
        plt.savefig(fn_wca)
        plt.close()

def plot_msd_graph(time_steps, msd, config, save_dir):
    plt.figure(figsize=(7, 6))
    plt.loglog(time_steps, msd, label='Simulation MSD', lw=2, color='navy')
    plt.loglog(time_steps, 4 * time_steps * (config['kBT']/config['gamma']), 
               'r--', alpha=0.5, label='Theory: 2.d.D.t')
    
    int_tag = 'ud' if config['integrator_type'] == 'underdamped' else 'od'
    wca_tag = 'wca' if config['use_wca'] else 'nowca'
    
    plt.xlabel('Time Lag $\\tau$')
    plt.ylabel('MSD $\\langle \\Delta r^2 \\rangle$')
    plt.title(f"Mean Squared Displacement\nIntegrator: {config['integrator_type']}, $\\gamma={config['gamma']}$ ({int_tag}-{wca_tag})")
    plt.legend()
    plt.grid(False)
    
    filename = os.path.join(save_dir, 'MSD_Analysis.png')
    plt.savefig(filename, dpi=150)
    plt.close()

def plot_rdf_graph(r, rdf, config, save_dir):
    if r is None or rdf is None:
        return
    plt.figure(figsize=(7, 6))
    plt.plot(r, rdf, lw=2, color='darkgreen', label='RDF')
    
    # Find peak
    peak_idx = np.argmax(rdf)
    peak_r = r[peak_idx]
    peak_val = rdf[peak_idx]
    
    plt.axvline(x=peak_r, color='red', linestyle='--', alpha=0.7, label=f'Peak (r={peak_r:.3f})')
    # plt.plot([], [], ' ', label=f'Peak @ r={peak_r:.3f}')
    
    int_tag = 'ud' if config['integrator_type'] == 'underdamped' else 'od'
    wca_tag = 'wca' if config['use_wca'] else 'nowca'
    
    plt.xlabel('Distance r')
    plt.ylabel('g(r)')
    plt.title(f"RDF - {int_tag} - {wca_tag}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    filename = os.path.join(save_dir, 'RDF_Analysis.png')
    plt.savefig(filename, dpi=150)
    plt.close()

# TODO: Add a function to plot velocity autocorrelation.

def plot_final_snapshot(R_traj, config, plot_config, save_dir):
    R_final = R_traj[-1]
    L = config['L']
    
    fig, ax = plt.subplots(figsize=(6, 6))
    limit = L / 2 + 1.0
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    
    int_tag = 'ud' if config['integrator_type'] == 'underdamped' else 'od'
    wca_tag = 'wca' if config['use_wca'] else 'nowca'
    ax.set_title(f"Final Simulation State\n({int_tag}-{wca_tag})")
    
    if plot_config['show_simbox']:
        rect = patches.Rectangle((-L/2, -L/2), L, L, 
                                 linewidth=2, edgecolor=plot_config['box_color'], 
                                 facecolor='none', linestyle='--')
        ax.add_patch(rect)
    
    radius = plot_config['plot_radius']
    for i in range(config['N']):
        circle = patches.Circle((R_final[i, 0], R_final[i, 1]), 
                                radius=radius, 
                                color=plot_config['particle_color'], 
                                alpha=0.7, ec='black')
        ax.add_patch(circle)
        
    filename = os.path.join(save_dir, 'Final_Snapshot.png')
    plt.savefig(filename, dpi=150)
    plt.close()

def generate_animation(R_traj, config, sim_settings, plot_config, save_dir):
    skip = plot_config['skip'] 
    traj_view = R_traj[::skip]
    
    fig, ax = plt.subplots(figsize=(6, 6))
    L = config['L']
    view_limit = L / 2 + 1.5
    ax.set_xlim(-view_limit, view_limit)
    ax.set_ylim(-view_limit, view_limit)
    ax.set_aspect('equal')
    
    int_tag = 'ud' if config['integrator_type'] == 'underdamped' else 'od'
    wca_tag = 'wca' if config['use_wca'] else 'nowca'
    ax.set_title(f"Simulation: {config['integrator_type']} ($\\gamma={config['gamma']}$)\n({int_tag}-{wca_tag})")
    
    if plot_config['show_simbox']:
        box = patches.Rectangle((-L/2, -L/2), L, L, 
                                linewidth=2, edgecolor=plot_config['box_color'], 
                                facecolor='none', linestyle='--')
        ax.add_patch(box)
    
    radius = plot_config['plot_radius']
    circles = []
    for _ in range(config['N']):
        c = patches.Circle((0, 0), radius=radius, 
                           color=plot_config['particle_color'], 
                           alpha=0.6, ec='black')
        circles.append(c)
        ax.add_patch(c)
        
    time_text = ax.text(0.05, 0.95, '', transform=ax.transAxes)

    def update(frame):
        coords = traj_view[frame]
        for i, circle in enumerate(circles):
            circle.center = (coords[i, 0], coords[i, 1])
        
        dt_eff = sim_settings['n_save'] * sim_settings['dt'] * skip
        current_time = frame * dt_eff
        time_text.set_text(f'Time: {current_time:.2f}')
        return circles + [time_text]

    anim = animation.FuncAnimation(fig, update, frames=len(traj_view), 
                                   interval=plot_config['interval'], 
                                   blit=True)
    
    filename = os.path.join(save_dir, 'Simulation_Movie.gif')
    anim.save(filename, writer='pillow', fps=plot_config['fps'])
    plt.close()
