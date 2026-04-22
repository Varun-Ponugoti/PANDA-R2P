"""
config.py
---------
All shared constants for the bidirectional RRT planner.
Import from here in every other module so constants
are defined in exactly one place.
"""

import numpy as np

# ---------------------------------------------------------
#  Robot
# ---------------------------------------------------------

DOF = 7                          # Franka Panda has 7 arm joints

# PyBullet assigns integer indices to every joint in the URDF.
# The 7 arm joints are indices 0-6.
PANDA_JOINT_INDICES = [0, 1, 2, 3, 4, 5, 6]

# Franka Panda joint limits (radians)
JOINT_LIMITS_LOW  = np.array([-2.8973, -1.7628, -2.8973,
                               -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_LIMITS_HIGH = np.array([ 2.8973,  1.7628,  2.8973,
                               -0.0698,  2.8973,  3.7525,  2.8973])

# ---------------------------------------------------------
#  RRT planner
# ---------------------------------------------------------

STEP_SIZE    = 0.20    # radians — finer steps thread through narrow gaps
MAX_ITER     = 5000   # more iterations for complex scenes with walls
GOAL_THRESH  = 0.10    # looser threshold — trees connect more easily

# ---------------------------------------------------------
#  Collision detection
# ---------------------------------------------------------

# getClosestPoints returns contacts within this distance (metres).
# 0.0 means only return contacts when bodies are actually touching.
# Increase (e.g. 0.02) to add a safety margin around obstacles.
COLLISION_MARGIN = 0.0

# ---------------------------------------------------------
#  Path optimisation
# ---------------------------------------------------------

# Number of intermediate configs checked along the straight-line
# interpolation between two waypoints when building the CBS
# (Collision Bounding Shape / swept volume check).
# Higher = more thorough collision check, slower optimisation.
CBS_STEPS = 10

# ---------------------------------------------------------
#  Quintic trajectory
# ---------------------------------------------------------

SIM_HZ       = 240     # PyBullet default simulation frequency
SEG_DURATION = 3.0     # seconds per RRT waypoint-to-waypoint segment