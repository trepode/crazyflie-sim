# Collective Decision-Making and Collision Avoidance in Crazyflie Swarms: Integrating Quorum Sensing and ORCA

This project investigates multi-UAV coordination and collision
avoidance using Crazyflie drones, focusing on the implementation
and experimental validation of the Optimal Reciprocal Collision
Avoidance (ORCA) algorithm.

## Project Overview

- Implementation of ORCA for multi-agent collision avoidance.
- Multi-drone simulations using CrazySim and Gazebo.
- Real-world experiments with Crazyflie drones.
- Motion capture integration using OptiTrack Motive and NatNet.
- Deadlock handling and velocity control.
- Experimental data analysis and performance evaluation.

## Repository Structure

- `src/` — Shared algorithms and utilities.
- `experiments/simulation/` — Simulation experiments.
- `experiments/real/` — Real-world flight experiments.
- `analysis/` — Data processing, metrics and visualization.
- `tests/` — Hardware and functionality tests.
- `archive/` — Previous implementations and experimental data.

## Installation

Clone the repository and install the Python dependencies:

    git clone https://github.com/trepode/crazyflie-sim.git
    cd crazyflie-sim
    pip install -r requirements.txt

Configure the environment variables using `.env.example` as
a reference.

## Experimental Evaluation

The experiments investigate collision avoidance performance under
different conditions, including:

- Safety radius and velocity variations.
- Symmetric and asymmetric drone trajectories.
- Yaw misalignment.
- Velocity damping.
- Deadlock conditions.
- Multi-drone crossing scenarios.

Performance is evaluated in terms of safety, trajectory efficiency
and navigation behaviour.
