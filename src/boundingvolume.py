"""
boundingvolume.py
-----------------
Bounding volume definitions and forward kinematics for the Franka Panda.
No external collision library — pure numpy geometry.

Bounding volumes
----------------
Each robot link is wrapped in a simple geometric primitive whose
parameters are derived directly from the Franka URDF joint origins:

  Links 1-7 : Cylinder  (radius r, height h, axis along z of link frame)
  Hand      : Box       (lx, ly, lz)

Forward kinematics
------------------
Computed from the URDF joint origins and rotation axes using
standard homogeneous transform chain — pure numpy, no PyBullet.

Joint transforms from the URDF (panda_arm_hand.urdf):
  joint1 : xyz=(0, 0, 0.333)       rpy=(0, 0, 0)         axis=z
  joint2 : xyz=(0, 0, 0)           rpy=(-pi/2, 0, 0)      axis=z
  joint3 : xyz=(0, -0.316, 0)      rpy=(pi/2, 0, 0)       axis=z
  joint4 : xyz=(0.0825, 0, 0)      rpy=(pi/2, 0, 0)       axis=z
  joint5 : xyz=(-0.0825, 0.384, 0) rpy=(-pi/2, 0, 0)      axis=z
  joint6 : xyz=(0, 0, 0)           rpy=(pi/2, 0, 0)       axis=z
  joint7 : xyz=(0.088, 0, 0)       rpy=(pi/2, 0, 0)       axis=z
  joint8 : xyz=(0, 0, 0.107)       rpy=(0, 0, 0)          fixed
  hand   : xyz=(0, 0, 0)           rpy=(0, 0, -pi/4)      fixed
"""

import numpy as np
from config import DOF, PANDA_JOINT_INDICES
import pybullet as p


# =========================================================
#  FORWARD KINEMATICS FROM URDF
# =========================================================

def _Rx(a):
    """4x4 rotation matrix about x by angle a."""
    ca, sa = np.cos(a), np.sin(a)
    return np.array([
        [1,  0,   0,  0],
        [0,  ca, -sa, 0],
        [0,  sa,  ca, 0],
        [0,  0,   0,  1],
    ], dtype=float)

def _Ry(a):
    """4x4 rotation matrix about y by angle a."""
    ca, sa = np.cos(a), np.sin(a)
    return np.array([
        [ ca, 0, sa, 0],
        [  0, 1,  0, 0],
        [-sa, 0, ca, 0],
        [  0, 0,  0, 1],
    ], dtype=float)

def _Rz(a):
    """4x4 rotation matrix about z by angle a."""
    ca, sa = np.cos(a), np.sin(a)
    return np.array([
        [ca, -sa, 0, 0],
        [sa,  ca, 0, 0],
        [ 0,   0, 1, 0],
        [ 0,   0, 0, 1],
    ], dtype=float)

def _T(x, y, z):
    """4x4 pure translation matrix."""
    M = np.eye(4)
    M[0, 3] = x
    M[1, 3] = y
    M[2, 3] = z
    return M

def _rpy(r, p_, y):
    """4x4 rotation from roll-pitch-yaw (URDF: Rz * Ry * Rx)."""
    return _Rz(y) @ _Ry(p_) @ _Rx(r)

def _joint_fixed(xyz, rpy):
    """4x4 fixed joint transform: translation then rotation."""
    return _T(*xyz) @ _rpy(*rpy)

def _joint_revolute(xyz, rpy, q):
    """
    4x4 revolute joint transform.
    Fixed part (xyz + rpy) followed by rotation by q about local z-axis.
    All Franka revolute joints rotate about their local z-axis.
    """
    return _T(*xyz) @ _rpy(*rpy) @ _Rz(q)


# URDF joint parameters: (xyz, rpy) for the fixed part of each joint
_JOINT_PARAMS = [
    ((0.0,     0.0,   0.333), ( 0.0,          0.0, 0.0)),  # joint 1
    ((0.0,     0.0,   0.0  ), (-np.pi/2,      0.0, 0.0)),  # joint 2
    ((0.0,    -0.316, 0.0  ), ( np.pi/2,      0.0, 0.0)),  # joint 3
    ((0.0825,  0.0,   0.0  ), ( np.pi/2,      0.0, 0.0)),  # joint 4
    ((-0.0825, 0.384, 0.0  ), (-np.pi/2,      0.0, 0.0)),  # joint 5
    ((0.0,     0.0,   0.0  ), ( np.pi/2,      0.0, 0.0)),  # joint 6
    ((0.088,   0.0,   0.0  ), ( np.pi/2,      0.0, 0.0)),  # joint 7
]

# Fixed transforms after joint 7
_T_JOINT8 = _joint_fixed((0.0, 0.0, 0.107), (0.0, 0.0,       0.0))
_T_HAND   = _joint_fixed((0.0, 0.0, 0.0  ), (0.0, 0.0, -np.pi/4))


def forward_kinematics(q):
    """
    Compute the world transform of each link frame for joint config q,
    following the URDF kinematic chain exactly.

    Each revolute joint: fixed_part(xyz, rpy) @ Rz(q_i)
    Fixed joints (joint8, hand_joint): fixed_part only.

    Args:
        q : (7,) joint angles in radians

    Returns:
        transforms : list of 8 (4,4) numpy arrays
                     [0..6] = link frames after joints 1-7
                     [7]    = hand frame (after joint8 + hand_joint)
    """
    T = np.eye(4)
    transforms = []

    for i in range(DOF):
        xyz, rpy = _JOINT_PARAMS[i]
        T = T @ _joint_revolute(xyz, rpy, q[i])
        transforms.append(T.copy())

    # Hand: chain joint8 and hand_joint onto joint7 frame
    transforms.append(T @ _T_JOINT8 @ _T_HAND)

    return transforms   # list of 8 (4,4) matrices


# =========================================================
#  BOUNDING VOLUME DEFINITIONS
#
#  Each entry: (shape, params, local_offset)
#
#  shape        : 'cylinder' or 'box'
#  params       :
#    cylinder   -> (radius, height)   height = cylinder body only
#    box        -> (lx, ly, lz)       full side lengths
#  local_offset : (3,) translation in the link frame from the
#                 joint origin to the centre of the primitive
#
#  Cylinder axis is always the local z-axis of the link frame.
# =========================================================

# s = 1.1 (sensitivity), di = s * dew
# Cylinder height is kept at actual link length — only radius scales.
# Hand box all three dimensions scale.
LINK_BVOLS = [
    # shape        params (di = 1.1*dew)    local_offset (x, y, z)
    ('cylinder', (0.055,  0.15),            (0.0, 0.0, -0.075)),  # link 1
    ('cylinder', (0.055,  0.20),            (0.0, 0.0, 0.0)),  # link 2
    ('cylinder', (0.044,  0.15),            (0.0, 0.0, -0.075)),  # link 3
    ('cylinder', (0.055, 0.20),            (0.0, 0.0, 0.0)),  # link 4
    ('cylinder', (0.065,  0.15),            (-0.0, 0.0, -0.2)),  # link 5
    ('cylinder', (0.044,  0.2),            (0.0, 0.0, -0.060)),  # link 6
    ('cylinder', (0.044, 0.15),            (0.0, 0.0, 0.00)),  # link 7
    ('box',      (0.10,   0.20,  0.12),     (0.0, 0.0, 0.055)),  # hand
]

LINK_NAMES = ['link1', 'link2', 'link3', 'link4',
              'link5', 'link6', 'link7', 'hand']


def get_bvol_world_transform(link_T, local_offset):
    """
    Compute the world position and orientation of a bounding volume.

    Args:
        link_T       : (4,4) world transform of the link frame
        local_offset : (3,) offset from link origin to BV centre in link frame

    Returns:
        pos : (3,) world position of BV centre
        R   : (3,3) world orientation matrix of BV (= link frame orientation)
    """
    offset_h = np.array([*local_offset, 1.0])
    pos = (link_T @ offset_h)[:3]
    R   = link_T[:3, :3]
    return pos, R


# =========================================================
#  set_joint_angles  — PyBullet only, for animation
# =========================================================

def set_joint_angles(robot: int, q):
    """
    Teleport the PyBullet robot to joint config q.
    Used ONLY for visualisation and animation.
    Collision checking is completely independent of PyBullet.

    Args:
        robot : PyBullet body id
        q     : sequence of 7 joint angles in radians
    """
    for idx, joint in enumerate(PANDA_JOINT_INDICES):
        p.resetJointState(robot, joint, q[idx])


# =========================================================
#  BOUNDING VOLUME VISUALISATION  (PyBullet)
#
#  Creates one visual-only PyBullet body per link bounding volume.
#  These bodies have no collision shape — they are purely for
#  visual feedback. They are moved every animation frame to match
#  the FK transforms so you can see exactly what geometry is being
#  used for collision checking.
#
#  Cylinders are rendered in cyan (40% transparent).
#  The hand box is rendered in orange (40% transparent).
# =========================================================

def build_bvol_visuals():
    """
    Create one PyBullet visual-only body per entry in LINK_BVOLS.

    Returns:
        visual_ids : list of 8 PyBullet body ids
    """
    rgba_cylinder = [0.0, 0.9, 0.9, 0.35]   # cyan, semi-transparent
    rgba_box      = [1.0, 0.6, 0.0, 0.35]   # orange, semi-transparent

    visual_ids = []
    for shape, params, _ in LINK_BVOLS:
        if shape == 'cylinder':
            radius, height = params
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius    = radius,
                length    = height,
                rgbaColor = rgba_cylinder
            )
        else:  # box
            lx, ly, lz = params
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents = [lx / 2, ly / 2, lz / 2],
                rgbaColor   = rgba_box
            )

        body_id = p.createMultiBody(
            baseMass                = 0,
            baseCollisionShapeIndex = -1,   # no collision — visual only
            baseVisualShapeIndex    = vis,
            basePosition            = [0, 0, 0],
            baseOrientation         = [0, 0, 0, 1]
        )
        visual_ids.append(body_id)

    print(f"Bounding volume visuals: {len(visual_ids)} bodies created.")
    return visual_ids


def _rot_to_quat(R):
    """
    Convert a (3,3) rotation matrix to a quaternion [x, y, z, w]
    using Shepperd's numerically stable method.
    """
    trace = R[0,0] + R[1,1] + R[2,2]
    if trace > 0:
        s  = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2,1] - R[1,2]) * s
        qy = (R[0,2] - R[2,0]) * s
        qz = (R[1,0] - R[0,1]) * s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s  = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
        qw = (R[2,1] - R[1,2]) / s
        qx = 0.25 * s
        qy = (R[0,1] + R[1,0]) / s
        qz = (R[0,2] + R[2,0]) / s
    elif R[1,1] > R[2,2]:
        s  = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
        qw = (R[0,2] - R[2,0]) / s
        qx = (R[0,1] + R[1,0]) / s
        qy = 0.25 * s
        qz = (R[1,2] + R[2,1]) / s
    else:
        s  = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
        qw = (R[1,0] - R[0,1]) / s
        qx = (R[0,2] + R[2,0]) / s
        qy = (R[1,2] + R[2,1]) / s
        qz = 0.25 * s
    return [qx, qy, qz, qw]


def update_bvol_visuals(visual_ids, q, base_z=0.0):
    """
    Move every bounding volume visual body to the correct world pose
    for joint configuration q.

    Uses the same forward_kinematics() and LINK_BVOLS local offsets
    that collision checking will use — so the visuals are pixel-exact
    representations of the actual bounding volumes.

    Args:
        visual_ids : list from build_bvol_visuals()
        q          : (7,) joint config in radians
        base_z     : world z of the robot base (TABLE_SURFACE_Z = 0.44)
    """
    base_offset = np.array([0.0, 0.0, base_z])
    transforms  = forward_kinematics(q)   # list of 8 (4,4)

    for i, body_id in enumerate(visual_ids):
        _, _, local_offset = LINK_BVOLS[i]

        # World transform: link frame * local offset (same as collision check)
        pos, R = get_bvol_world_transform(transforms[i], local_offset)
        pos    = pos + base_offset   # shift up by robot base height

        p.resetBasePositionAndOrientation(
            body_id,
            pos.tolist(),
            _rot_to_quat(R)
        )


# =========================================================
#  OBSTACLE BOUNDING VOLUMES
#
#  Each obstacle in the scene is wrapped in a bounding volume
#  that matches its shape exactly.
#
#  Format per entry:
#    name         : str   — identifier for debug/reference
#    shape        : 'cylinder', 'box', or 'sphere'
#    params       : cylinder -> (radius, height)
#                   box      -> (lx, ly, lz)   full side lengths
#                   sphere   -> (radius,)
#    position     : [x, y, z]  world centre of the obstacle
#    rgba         : [r, g, b, a]  visual colour (semi-transparent)
#
#  TABLE_SURFACE_Z = 0.44  (robot base height)
#  Object z centres are computed as S + half_height.
# =========================================================

_S = 0.44   # TABLE_SURFACE_Z

# di = s * dew,  s = 1.1
# Each dimension is scaled by 1.1 so the BV is 10% larger than the object.
OBSTACLE_BVOLS = [
    # ── table objects ─────────────────────────────────────────────────────
    {'name': 'box1',
     'shape': 'box',      'params': (0.11, 0.11, 0.154),
     'position': [0.55,  0.25, _S + 0.154/2]},

    {'name': 'cereal',
     'shape': 'box',      'params': (0.088, 0.066, 0.242),
     'position': [0.60, -0.20, _S + 0.242/2]},

    {'name': 'cup',
     'shape': 'cylinder', 'params': (0.044, 0.132),
     'position': [0.40, -0.28, _S + 0.132/2]},

    {'name': 'ball',
     'shape': 'sphere',   'params': (0.044,),
     'position': [0.50,  0.05, _S + 0.044]},

    {'name': 'can',
     'shape': 'cylinder', 'params': (0.0385, 0.1265),
     'position': [0.48, -0.18, _S + 0.1265/2]},

    {'name': 'book',
     'shape': 'box',      'params': (0.22, 0.154, 0.022),
     'position': [0.35,  0.30, _S + 0.022/2]},

    # ── open drop box — 5 panels (di = 1.1 * panel dimensions) ───────────
    {'name': 'dbox_floor',
     'shape': 'box',
     'params': (0.363, 0.363, 0.0165),
     'position': [-0.10, -0.45, _S]},

    {'name': 'dbox_front',
     'shape': 'box',
     'params': (0.0165, 0.363, 0.198),
     'position': [-0.10 + 0.15 + 0.0075, -0.45, _S + 0.015 + 0.18/2]},

    {'name': 'dbox_back',
     'shape': 'box',
     'params': (0.0165, 0.363, 0.198),
     'position': [-0.10 - 0.15 - 0.0075, -0.45, _S + 0.015 + 0.18/2]},

    {'name': 'dbox_left',
     'shape': 'box',
     'params': (0.33, 0.0165, 0.198),
     'position': [-0.10, -0.45 + 0.15 + 0.0075, _S + 0.015 + 0.18/2]},

    {'name': 'dbox_right',
     'shape': 'box',
     'params': (0.33, 0.0165, 0.198),
     'position': [-0.10, -0.45 - 0.15 - 0.0075, _S + 0.015 + 0.18/2]},

   # ── dividing wall (commented out — uncomment when wall is active) ─────
    {'name': 'wall',
     'shape': 'box',      'params': (0.385, 0.044, 0.495),
     'position': [0.50, 0.05, _S + 0.495/2]},
]

def build_obstacles_bounding_box(obstacleList):
    rgba = [1.0, 0.2, 0.2, 0.30]

    obs_visual_ids = []

    for obs in obstacleList:
        shape = obs['shape']
        params = obs['params']
        pos = obs['position']

        if shape == 'box':
            lx, ly, lz = params
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents = [lx/2, ly/2, lz/2],
                rgbaColor   = rgba
            )
        elif shape == 'cylinder':
            radius, height = params
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius    = radius,
                length    = height,
                rgbaColor = rgba
            )
        elif shape == 'sphere':
            radius, = params
            vis = p.createVisualShape(
                p.GEOM_SPHERE,
                radius    = radius,
                rgbaColor = rgba
            )
        else:
            raise ValueError(f"Unknown shape '{shape}' in OBSTACLE_BVOLS")

        body_id = p.createMultiBody(
            baseMass                = 0,
            baseCollisionShapeIndex = -1,
            baseVisualShapeIndex    = vis,
            basePosition            = pos,
            baseOrientation         = [0, 0, 0, 1]
        )
        obs_visual_ids.append(body_id)

    print(f"Obstacle bounding volume visuals: {len(obs_visual_ids)} bodies created.")
    return obs_visual_ids


def build_obstacle_bvol_visuals():
    """
    Create one PyBullet visual-only body per entry in OBSTACLE_BVOLS.

    All bodies use a red semi-transparent colour so they are
    visually distinct from the cyan robot link bounding volumes.

    Returns:
        obs_visual_ids : list of PyBullet body ids, same order as OBSTACLE_BVOLS
    """
    rgba = [1.0, 0.2, 0.2, 0.30]   # red, semi-transparent

    obs_visual_ids = []
    for obs in OBSTACLE_BVOLS:
        shape  = obs['shape']
        params = obs['params']
        pos    = obs['position']

        if shape == 'box':
            lx, ly, lz = params
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents = [lx/2, ly/2, lz/2],
                rgbaColor   = rgba
            )
        elif shape == 'cylinder':
            radius, height = params
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius    = radius,
                length    = height,
                rgbaColor = rgba
            )
        elif shape == 'sphere':
            radius, = params
            vis = p.createVisualShape(
                p.GEOM_SPHERE,
                radius    = radius,
                rgbaColor = rgba
            )
        else:
            raise ValueError(f"Unknown shape '{shape}' in OBSTACLE_BVOLS")

        body_id = p.createMultiBody(
            baseMass                = 0,
            baseCollisionShapeIndex = -1,
            baseVisualShapeIndex    = vis,
            basePosition            = pos,
            baseOrientation         = [0, 0, 0, 1]
        )
        obs_visual_ids.append(body_id)

    print(f"Obstacle bounding volume visuals: {len(obs_visual_ids)} bodies created.")
    return obs_visual_ids

# =========================================================
#  PATH BOUNDING VOLUME CYLINDERS
#
#  After the optimised path is generated, each consecutive
#  pair of EE Cartesian positions (Pi, Pi+1) defines a
#  cylinder whose:
#    - centre  = (Pi + Pi+1) / 2
#    - length  = ||Pi+1 - Pi||
#    - axis    = direction from Pi to Pi+1
#    - radius  = _PATH_CYL_RADIUS
#
#  The rotation that aligns the cylinder's local z-axis
#  with the segment direction vi uses the Rodriguez formula:
#    ni    = (z x vi) / ||z x vi||
#    theta = arccos(z . vi_unit)
#    R     = I + sin(theta)[ni x] + (1-cos(theta))[ni x]^2
# =========================================================

_PATH_CYL_RADIUS = 0.025   # metres — radius of each path segment cylinder
_BASE_Z          = 0.44   # robot base z in world frame (TABLE_SURFACE_Z)


def _ee_world_pos(q) -> np.ndarray:
    """
    Return the end-effector world position for joint config q.
    Uses the hand frame (index 7) from forward_kinematics.
    """
    T_hand = forward_kinematics(q)[7]
    return T_hand[:3, 3] + np.array([0.0, 0.0, _BASE_Z])


def _rot_to_quat(R: np.ndarray) -> list:
    """
    Convert (3,3) rotation matrix to quaternion [x, y, z, w]
    using Shepperd's numerically stable method.
    """
    trace = R[0,0] + R[1,1] + R[2,2]
    if trace > 0:
        s  = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2,1] - R[1,2]) * s
        qy = (R[0,2] - R[2,0]) * s
        qz = (R[1,0] - R[0,1]) * s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s  = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
        qw = (R[2,1] - R[1,2]) / s
        qx = 0.25 * s
        qy = (R[0,1] + R[1,0]) / s
        qz = (R[0,2] + R[2,0]) / s
    elif R[1,1] > R[2,2]:
        s  = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
        qw = (R[0,2] - R[2,0]) / s
        qx = (R[0,1] + R[1,0]) / s
        qy = 0.25 * s
        qz = (R[1,2] + R[2,1]) / s
    else:
        s  = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
        qw = (R[1,0] - R[0,1]) / s
        qx = (R[0,2] + R[2,0]) / s
        qy = (R[1,2] + R[2,1]) / s
        qz = 0.25 * s
    return [qx, qy, qz, qw]


def _segment_rotation(vi_unit: np.ndarray) -> np.ndarray:
    """
    Compute rotation matrix R that maps world-z onto vi_unit
    using the Rodriguez axis-angle formula.

    Args:
        vi_unit : (3,) unit vector of the segment direction

    Returns:
        R : (3,3) rotation matrix
    """
    z         = np.array([0.0, 0.0, 1.0])
    cross     = np.cross(z, vi_unit)
    cross_len = np.linalg.norm(cross)

    if cross_len < 1e-9:
        # Already aligned or anti-aligned with z
        return np.eye(3) if np.dot(z, vi_unit) > 0 else np.diag([1., -1., -1.])

    ni    = cross / cross_len
    theta = np.arccos(np.clip(np.dot(z, vi_unit), -1.0, 1.0))

    nx, ny, nz = ni
    S = np.array([[ 0,  -nz,  ny],
                  [ nz,  0,  -nx],
                  [-ny,  nx,   0]], dtype=float)

    return np.eye(3) + np.sin(theta) * S + (1 - np.cos(theta)) * S @ S


def _sample_path(ee_positions: list, joint_configs: list,
                  n_samples: int):
    """
    Interpolate n_samples evenly-spaced points along the path,
    returning both EE positions and joint configs at each sample.

    Uses arc-length parameterisation so samples are evenly spread
    along the actual Cartesian distance of the path.

    Args:
        ee_positions  : list of [x,y,z] EE world positions
        joint_configs : list of (DOF,) joint configs — same length
        n_samples     : number of sample points

    Returns:
        ee_sampled    : list of n_samples (3,) EE positions
        q_sampled     : list of n_samples (DOF,) joint configs
    """
    pts  = [np.array(e, dtype=float) for e in ee_positions]
    qs   = [np.array(q, dtype=float) for q in joint_configs]

    # Cumulative arc-length
    arc = [0.0]
    for i in range(1, len(pts)):
        arc.append(arc[-1] + np.linalg.norm(pts[i] - pts[i-1]))
    total_len = arc[-1]

    if total_len < 1e-9:
        n = min(n_samples, len(pts))
        return pts[:n], qs[:n]

    ee_sampled = []
    q_sampled  = []

    for k in range(n_samples):
        s = total_len * k / (n_samples - 1)
        for i in range(len(arc) - 1):
            if arc[i] <= s <= arc[i+1]:
                seg_len = arc[i+1] - arc[i]
                t = (s - arc[i]) / seg_len if seg_len > 1e-9 else 0.0
                ee_sampled.append(pts[i] + t * (pts[i+1] - pts[i]))
                q_sampled.append(qs[i]  + t * (qs[i+1]  - qs[i]))
                break
        else:
            ee_sampled.append(pts[-1])
            q_sampled.append(qs[-1])

    return ee_sampled, q_sampled


def _sample_ee_positions(ee_positions: list, n_samples: int) -> list:
    """Legacy wrapper — EE positions only."""
    ee, _ = _sample_path(ee_positions, ee_positions, n_samples)
    return ee


def build_path_bvol(ee_positions: list, path_opt: list,
                    n_cylinders: int = 10):
    """
    Build visual-only cylinder bounding volumes along the optimised path.

    Interpolates n_cylinders+1 evenly-spaced sample points along the
    path (both EE positions and joint configs), then builds one cylinder
    per segment between consecutive samples.

    The joint configs at each sample node are returned so rewire.py
    can use them directly as anchor configs — no IK needed.

    Args:
        ee_positions : list of [x,y,z] EE world positions
        path_opt     : list of (DOF,) joint configs (same length)
        n_cylinders  : number of cylinders to place along the path

    Returns:
        cyl_ids   : list of PyBullet body ids
        samples   : list of (3,) EE positions at each node
        q_samples : list of (DOF,) joint configs at each node
    """
    # Interpolate to get n_cylinders+1 evenly-spaced sample nodes
    samples, q_samples = _sample_path(
        ee_positions, path_opt, n_cylinders + 1)

    rgba    = [0.0, 0.85, 0.2, 0.30]   # green, semi-transparent
    cyl_ids = []

    for i in range(len(samples) - 1):
        Pi  = np.array(samples[i])
        Pi1 = np.array(samples[i + 1])

        vi     = Pi1 - Pi
        length = np.linalg.norm(vi)

        if length < 1e-9:
            continue

        vi_unit = vi / length
        centre  = (Pi + Pi1) / 2.0
        R       = _segment_rotation(vi_unit)
        quat    = _rot_to_quat(R)

        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius    = _PATH_CYL_RADIUS,
            length    = length,
            rgbaColor = rgba
        )
        body_id = p.createMultiBody(
            baseMass                = 0,
            baseCollisionShapeIndex = -1,
            baseVisualShapeIndex    = vis,
            basePosition            = centre.tolist(),
            baseOrientation         = quat
        )
        cyl_ids.append(body_id)

    print(f"Path bounding volume: {len(cyl_ids)} cylinders created.")
    return cyl_ids, samples, q_samples
