from typing import Dict, List

import matplotlib as mpl

# Display parameters
params = {
    "font.size": 22,
    "axes.labelsize": 22,
    "axes.titlesize": 22,
    "legend.fontsize": 20,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "text.usetex": False,
    "axes.titlepad": 10,
    "lines.linewidth": 3,
    "lines.markersize": 8,
}
mpl.rcParams.update(params)


# Some common naming configuration
env_names: Dict = {
    "navigation_modified_vel": "Velocity-Controlled Navigation",
    "navigation_modified_obstacles_force": "Force-Controlled Obstacles Navigation",
    "navigation_modified_force": "Force-Controlled Navigation",
    "mujoco_inverted_pendulum_torque": "Pendulum",
    "mujoco_halfcheetah_torque": "HalfCheetah",
    "mujoco_walker2d_torque": "Walker",
    "RoboMaster": "RoboMaster",
}

env_order: List = [
    "navigation_modified_vel",
    "navigation_modified_force",
    "mujoco_inverted_pendulum_torque",
    "mujoco_halfcheetah_torque",
    "RoboMaster",
]
