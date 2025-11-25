Brownian Dynamics Simulation

This project simulates Brownian dynamics of particles both underdamped and overdamped in a 2D harmonic trap with optional WCA interactions.

Structure:
- config.py: Configuration parameters (User can change the parameters here).
- dynamics.py: Physics engine (forces and integrators).
- analyzer.py: Data analysis (MSD, RDF).
- visualizer.py: Plotting and animation.
- main.py: Main script to run the simulation.

How to Run:
1. Install dependencies using conda:
   
   `conda env create -f env.yml`
   
   `conda activate brownian`

3. Run the simulation:
   
   `python main.py`

Output:
Results are saved in the 'output_...' directory, including:
- Trajectory data (.npy, .csv)
- Plots (.png)
- Animation (.gif)



