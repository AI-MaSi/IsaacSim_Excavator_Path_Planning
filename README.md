# IsaacSim Excavator Path Planning

This project implements excavator path planning simulations for NVIDIA IsaacSim / Isaac Lab.
The code is built around a scaled 1:14 excavator model and runs path planning and trajectory execution for a box pick/place task using a custom excavator robot configuration.

## What this project contains

- `run_sim.py` - main file for launching the Isaac Lab simulation.
- `configuration_files/pathing_config.py` - environment and planner configuration values.
- `configuration_files/control_config.yaml` - inverse kinematics and actuator control settings.
- `robots/masi.py` - custom excavator robot definition and USD model path placeholder.
- `pathing/` - path planning algorithms and utilities (A*, RRT, RRT*, PRM, 3D and plane planners).
- `sim_controllers/` - differential IK controller used to execute planned paths in simulation.
- `logs_sim/` - logging data and analysis scripts for trajectories and metrics.

## Prerequisites

- installed and configured NVIDIA IsaacSim / Isaac Lab environment (tested with IsaacSim 5.1.0).

> Recommended: run from the `IsaacLab` root directory so the Isaac Lab app launcher resolves the package paths correctly.

## Setup

1. Open a terminal at the Isaac Lab root, for example:

```powershell
cd C:\Projects\Ai-MaSi\IsaacSim-5.1.0\IsaacLab
```

2. Ensure the custom robot config is available in the IsaacLab asset package:

- Copy `scripts\IsaacSim_Excavator_Path_Planning\robots\masi.py` into
  `source\isaaclab_assets\isaaclab_assets\robots` if it is not already present.
- Open `scripts\IsaacSim_Excavator_Path_Planning\robots\masi.py` and update the `usd_path` in `MASI_PATHING_CFG` to point to excavator USD model file.

3. Activate the Isaac Lab Python environment before launching.

## Running the simulation

Use the Isaac Lab launcher to execute `run_sim.py`.

### Windows

```powershell
.\isaaclab.bat -p scripts\IsaacSim_Excavator_Path_Planning\run_sim.py --algorithm a_star --draw
```

### Linux/macOS

```bash
./isaaclab.sh -p scripts/IsaacSim_Excavator_Path_Planning/run_sim.py --algorithm a_star --draw
```

### Common run options

- `--algorithm`: choose one of `a_star`, `rrt`, `rrt_star`, `prm`, `a_star_plane`, `rrt_plane`, `rrt_star_plane`, `prm_plane`.
- `--debug`: enable verbose logging.
- `--draw`: draw the full planned path in the scene.
- `--log`: save trajectory CSV and metrics logs.
- `--debug-planning`: print verbose planner internals.
- `--pause-on-goal`: pause the simulation once the goal is reached.
- `--headless`: run without rendering (supported by Isaac Lab launcher).

### Optional planner overrides

- `--safety-margin <float>`: override obstacle safety margin.
- `--speed <float>`: override end effector speed in meters/second.
- `--grid-resolution <float>`: override A* grid resolution.
- `--num-trajectories <int>`: stop after logging N trajectories.
- `--log-dir <path>`: override the folder where logs are written.
- `--point-b-pos X Y Z`: override the world-space target position for point B.
- `--point-set-name <name>`: optional label used for the point configuration.

## Recommended first command

```powershell
.\isaaclab.bat -p scripts\IsaacSim_Excavator_Path_Planning\run_sim.py --algorithm rrt --draw --log
```

## Configuration

- `configuration_files/pathing_config.py` defines the start/end points, wall position, KLT bin placement, planner settings, and execution tolerances.
- `configuration_files/control_config.yaml` contains the IK controller and actuator velocity/effort limits.
- `robots/masi.py` defines the excavator articulation and must be updated with a valid USD model path.

## Logs and analysis

- `logs_sim/trajectory_visualization.py` - visualize logged trajectories.
- `logs_sim/plot_metrics.py` - plot performance metrics across experiments.
- `logs_sim/sensitivity_analysis.py` - analyze parameter sensitivity.

## Notes

- If Python cannot import `isaaclab` or `isaaclab_assets`, confirm you are running from the IsaacLab root and that the Isaac Lab environment is activated.
- Keep `robots/masi.py` synced with the local USD asset path; the simulation requires a valid excavator model file.
- Plane variants (`*_plane`) use simplified planar planning in the X-Z plane, while non-plane algorithms operate in full 3D.
