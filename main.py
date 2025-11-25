import numpy as np
import os
import time

# Local modules
import config
import dynamics
import analyzer
import visualizer

def run_simulation(config_dict, sim_settings):
    N, dim = config_dict['N'], config_dict['dim']
    L = config_dict['L']
    mass = config_dict['mass']
    
    dt = sim_settings['dt']
    n_steps = sim_settings['n_steps']
    n_save = sim_settings['n_save']
    integrator_type = config_dict['integrator_type']
    
    print(f"Simulating for {n_steps} steps...")
    
    R = (L * 0.8) * np.random.rand(N, dim) - (L * 0.8) / 2
    V = np.zeros((N, dim)) 
    F = dynamics.compute_total_force(R, config_dict)
    
    n_frames = n_steps // n_save
    R_traj = np.zeros((n_frames, N, dim))
    V_traj = np.zeros((n_frames, N, dim))
    
    save_idx = 0
    
    for step in range(n_steps):

        if integrator_type == 'underdamped':
            R, V = dynamics.baoab_step(R, V, F, dt, config_dict)
            F = dynamics.compute_total_force(R, config_dict)
            V = V + (0.5 * dt / mass) * F # Final B of BAOAB
        elif integrator_type == 'overdamped':
            R = dynamics.euler_maruyama_step(R, F, dt, config_dict)
            F = dynamics.compute_total_force(R, config_dict)
            
        if step % n_save == 0:
            R_traj[save_idx] = R
            V_traj[save_idx] = V
            save_idx += 1
            
    return R_traj, V_traj

def main():
    phys_config = config.CONFIG
    sim_settings = config.SIM_SETTINGS
    plot_settings = config.PLOT_CONFIG
    
    print("Generating Potential Previews...")
    visualizer.plot_potential_previews(phys_config, config.FIG_DIR)
    
    start_time = time.time()
    R_traj, V_traj = run_simulation(phys_config, sim_settings)
    print("Simulation done...")
    
    print("Saving Data...")
    r_path = os.path.join(config.DATA_DIR, 'trajectory_positions.npy')
    v_path = os.path.join(config.DATA_DIR, 'trajectory_velocities.npy')
    np.save(r_path, R_traj)
    np.save(v_path, V_traj)
    
    print("Calculating MSD...")
    time_steps, msd = analyzer.calculate_msd(R_traj, sim_settings['dt'], sim_settings['n_save'])
    analyzer.save_to_csv(os.path.join(config.DATA_DIR, 'msd_data.csv'), 
                         zip(time_steps, msd), ['Time', 'MSD'])
    print(f"Saved MSD data to {os.path.join(config.DATA_DIR, 'msd_data.csv')}")
    
    print("Plotting MSD...")
    
    visualizer.plot_msd_graph(time_steps, msd, phys_config, config.FIG_DIR)
    
    if phys_config['use_wca']:
        print("Calculating RDF...")
        r, rdf = analyzer.calculate_rdf(R_traj, phys_config)
        analyzer.save_to_csv(os.path.join(config.DATA_DIR, 'rdf_data.csv'), 
                             zip(r, rdf), ['r', 'g(r)'])
        print(f"Saved RDF data to {os.path.join(config.DATA_DIR, 'rdf_data.csv')}")
        print("Plotting RDF...")
        visualizer.plot_rdf_graph(r, rdf, phys_config, config.FIG_DIR)
    
    print("Plotting Final Snapshot...")
    visualizer.plot_final_snapshot(R_traj, phys_config, plot_settings, config.FIG_DIR)
    
    print("Generating Animation...")
    try:
        visualizer.generate_animation(R_traj, phys_config, sim_settings, plot_settings, config.FIG_DIR)
        print("Animation saved.")
    except Exception as e:
        print(f"Error saving animation: {e}")
    
    print("All Done!")

if __name__ == "__main__":
    main()
