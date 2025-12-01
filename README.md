# Cart-Pole Control (MPC + RL) — How to Run

This repo contains two runnable demos for a job interview showcase: an MPC controller and a PPO RL agent stabilizing a cart‑pole. Follow the quick steps below to run either demo or train your own agent.

## Project Structure
```
main.m                  # Entry point to run TEST or TRAIN
src/controllers/run_mpc.m
src/controllers/run_rl.m
src/env/CartPoleEnv.m
src/training/train_agent.m
models/                 # Saved agents (e.g., DefaultAgent.mat)
```

## Prerequisites
- MATLAB R2022b+ recommended
- Toolboxes:
  - Control System Toolbox (for `ss`, `c2d`)
  - Reinforcement Learning Toolbox (for `rlPPOAgent`, environment APIs)

Check toolboxes in MATLAB:
```matlab
ver
```

## Quick Run (MPC Demo)
1. Open MATLAB at the project root.
2. In `main.m` set:
```matlab
OPERATION_MODE = 'TEST';
CONTROLLER_TYPE = 'MPC';
ENABLE_VIDEO = false;       % set true to record MP4
ENABLE_PLOT_SAVE = true;    % saves PNG + FIG to results/
INITIAL_THETA = -20;        % initial pole angle in degrees
```
3. Run:
```matlab
run('main.m');
```
4. Output:
- Live animation window (closes at end).
- Plots saved to `results/MPC_Results.(png|fig)`.
- Optional video `results/MPC_Simulation.mp4` if enabled.

## Quick Run (RL Demo)
1. Ensure you have an agent `.mat` in `models/` (default: `DefaultAgent.mat`).
2. In `main.m` set:
```matlab
OPERATION_MODE = 'TEST';
CONTROLLER_TYPE = 'RL';
ENABLE_VIDEO = false;
ENABLE_PLOT_SAVE = true;
INITIAL_THETA = -20;
```
3. Run `main.m`. The script calls `run_rl.m`, loads the agent, runs the sim, and saves `results/RL_Results.(png|fig)` (plus optional `RL_Simulation.mp4`).

## Train Your Own RL Agent (PPO)
1. In `main.m` set:
```matlab
OPERATION_MODE = 'TRAIN';
MODEL_NAME = "MyNewAgent";   % will save to models/MyNewAgent.mat
```
2. Run `main.m`.
3. During save, if `models/MyNewAgent.mat` exists, you’ll be prompted to overwrite or auto-suffix.

## Tuning & Tips
- Change initial condition via `INITIAL_THETA` (degrees) in `main.m`.
- RL reward weights live in `src/env/CartPoleEnv.m` (e.g., `WeightAction`, `WeightAngleVelocity`).
- For faster demos, disable `ENABLE_VIDEO`.

## Common Issues
- `Undefined function 'c2d'`: install Control System Toolbox.
- `Undefined function or variable 'rlPPOAgent'`: install Reinforcement Learning Toolbox.
- Slow visuals with video enabled: set `ENABLE_VIDEO = false`.

## 📊 Results & Demonstrations

1. Performance Comparison: MPC vs. RL

The following comparison highlights the difference between the model-based approach (MPC) and the model-free learned policy (RL/PPO).

- Task 1: MPC Stabilization
- Task 2: RL (PPO) Stabilization

<img src="media/mpc_video.gif" width="600">
<img src="media/rl_video.gif" width="600">

- Characteristics (MPC): Smooth, optimal control trajectory using known physics (RK4).
- Characteristics (RL): Robust learned behavior. Note the slight micro-adjustments typical of stochastic policies.

<img src="media/MPC_Results.png" width="600">
<img src="media/RL_Results_Plot.png" width="600">

- MPC Plot: Smooth control input (black line) and zero steady-state error.
- RL Plot: Stable upright position with filtered control actions.

2. RL Training Progression

The PPO agent was trained over 5000 episodes. The graph below demonstrates the "Eureka Moment" around episode 1500, where the agent discovers the optimal policy to maximize the survival reward while minimizing control effort penalties.

<div align="center">
  <img src="media/stats.png" width="800">
  <p><em>Figure: Average Reward (Blue) and Critic Estimate Q0 (Orange) over training episodes.</em></p>
</div>


