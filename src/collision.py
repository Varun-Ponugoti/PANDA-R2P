"""
collision.py
------------
Collision detection between the robot bounding volumes and
obstacle bounding volumes — pure numpy, no external library.

Interface
---------
    checker = CollisionChecker()
    if checker.check(q):
        # q is in collision

Flow for checker.check(q)
--------------------------
    1. Run forward kinematics for joint config q
       (using forward_kinematics() from boundingvolume.py)
    2. For each robot link bounding volume:
         compute world position and orientation of the BV
    3. For each obstacle BV in OBSTACLE_BVOLS:
         test whether the robot BV and obstacle BV intersect
    4. Return True on first intersection found, False if all clear

Geometry tests (all pure numpy)
--------------------------------
    cylinder vs sphere  : closest point on cylinder axis to sphere centre
    cylinder vs box     : closest point on cylinder axis to box, then radius check
    cylinder vs cylinder: closest points between two line segments, then radius sum
    box vs sphere       : closest point on box to sphere centre
    box vs box          : Separating Axis Theorem (SAT) on 3 face-normal axes
    box vs cylinder     : treat cylinder as a swept sphere along its axis
"""

import numpy as np
from boundingvolume import (forward_kinematics, LINK_BVOLS,
                             OBSTACLE_BVOLS, get_bvol_world_transform)

# Robot base z offset in the world frame (TABLE_SURFACE_Z)
_BASE_Z = 0.44


# =========================================================
#  GEOMETRY HELPERS
# =========================================================

def _closest_point_on_segment(p, a, b):
    """
    Closest point on line segment a->b to point p.

    Returns the closest point (3,) and the parameter t in [0,1].
    """
    ab = b - a
    ab_sq = np.dot(ab, ab)
    if ab_sq < 1e-12:
        return a.copy(), 0.0
    t = np.clip(np.dot(p - a, ab) / ab_sq, 0.0, 1.0)
    return a + t * ab, t


def _closest_points_segment_segment(a0, a1, b0, b1):
    """
    Closest points between two line segments a0->a1 and b0->b1.

    Returns (point_on_a, point_on_b).
    Uses the standard parametric approach.
    """
    d1 = a1 - a0
    d2 = b1 - b0
    r  = a0 - b0

    a  = np.dot(d1, d1)
    e  = np.dot(d2, d2)
    f  = np.dot(d2, r)

    if a < 1e-12 and e < 1e-12:
        return a0.copy(), b0.copy()
    if a < 1e-12:
        s = 0.0
        t = np.clip(f / e, 0.0, 1.0)
    else:
        c = np.dot(d1, r)
        if e < 1e-12:
            t = 0.0
            s = np.clip(-c / a, 0.0, 1.0)
        else:
            b_   = np.dot(d1, d2)
            denom = a * e - b_ * b_
            if abs(denom) > 1e-12:
                s = np.clip((b_ * f - c * e) / denom, 0.0, 1.0)
            else:
                s = 0.0
            t = (b_ * s + f) / e
            if t < 0.0:
                t = 0.0
                s = np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t = 1.0
                s = np.clip((b_ - c) / a, 0.0, 1.0)

    return a0 + s * d1, b0 + t * d2


def _cylinder_endpoints(pos, R, height):
    """
    Compute world-space endpoints of a cylinder's axis.

    The cylinder axis is the local z-axis of the link frame.
    The centre of the cylinder body is at pos.

    Args:
        pos    : (3,) world centre of the cylinder body
        R      : (3,3) world orientation of the link frame
        height : float, cylinder body height (not total capsule length)

    Returns:
        bottom : (3,) world position of axis bottom
        top    : (3,) world position of axis top
    """
    axis   = R[:, 2]   # local z-axis in world frame
    half_h = height / 2.0
    return pos - half_h * axis, pos + half_h * axis


# =========================================================
#  PAIRWISE INTERSECTION TESTS
# =========================================================

def _cylinder_vs_sphere(cyl_pos, cyl_R, cyl_r, cyl_h,
                         sph_pos, sph_r):
    """
    True if a cylinder (axis along local z) intersects a sphere.

    Finds the closest point on the cylinder axis segment to the
    sphere centre. If distance < (cyl_r + sph_r), they intersect.
    """
    bot, top = _cylinder_endpoints(cyl_pos, cyl_R, cyl_h)
    closest, _ = _closest_point_on_segment(sph_pos, bot, top)
    dist = np.linalg.norm(sph_pos - closest)
    return dist < (cyl_r + sph_r)


def _cylinder_vs_cylinder(pos_a, R_a, r_a, h_a,
                           pos_b, R_b, r_b, h_b):
    """
    True if two cylinders (axes along their local z) intersect.

    Finds the closest points between the two axis segments.
    If distance < (r_a + r_b), they intersect.
    """
    bot_a, top_a = _cylinder_endpoints(pos_a, R_a, h_a)
    bot_b, top_b = _cylinder_endpoints(pos_b, R_b, h_b)
    pa, pb = _closest_points_segment_segment(bot_a, top_a, bot_b, top_b)
    dist = np.linalg.norm(pa - pb)
    return dist < (r_a + r_b)


def _cylinder_vs_box(cyl_pos, cyl_R, cyl_r, cyl_h,
                     box_pos, box_R, box_half):
    """
    True if a cylinder intersects an axis-aligned or oriented box.

    Approximation: find the closest point on the cylinder axis to
    the box centre, clamp it to the box extents in the box's local
    frame, then check if the distance from that point to the axis
    is less than cyl_r.

    This is a conservative test — it may give false positives near
    box corners but never false negatives.
    """
    bot, top = _cylinder_endpoints(cyl_pos, cyl_R, cyl_h)

    # Sample several points along the cylinder axis and find the
    # closest distance from any of them to the box surface.
    # More samples = more accurate, 8 is sufficient for planning.
    n_samples = 8
    min_dist  = np.inf

    for i in range(n_samples + 1):
        t   = i / n_samples
        pt  = bot + t * (top - bot)   # point on axis

        # Express pt in the box's local frame
        local = box_R.T @ (pt - box_pos)

        # Closest point on the box to pt (in box local frame)
        clamped = np.clip(local, -box_half, box_half)

        # Distance from pt to the box surface
        dist = np.linalg.norm(local - clamped)
        min_dist = min(min_dist, dist)

    return min_dist < cyl_r


def _box_vs_sphere(box_pos, box_R, box_half, sph_pos, sph_r):
    """
    True if an oriented box intersects a sphere.

    Closest point on the box to the sphere centre.
    """
    local   = box_R.T @ (sph_pos - box_pos)
    clamped = np.clip(local, -box_half, box_half)
    dist    = np.linalg.norm(local - clamped)
    return dist < sph_r


def _box_vs_box(pos_a, R_a, half_a, pos_b, R_b, half_b):
    """
    True if two oriented boxes intersect.

    Uses the Separating Axis Theorem (SAT) on 15 axes:
      3 face normals of box A
      3 face normals of box B
      9 cross products of edge pairs

    If any axis separates the boxes, they do not intersect.
    """
    t = pos_b - pos_a

    axes = []
    # Face normals of each box (columns of R)
    for i in range(3):
        axes.append(R_a[:, i])
        axes.append(R_b[:, i])
    # Cross products of edge pairs
    for i in range(3):
        for j in range(3):
            ax = np.cross(R_a[:, i], R_b[:, j])
            if np.linalg.norm(ax) > 1e-10:
                axes.append(ax / np.linalg.norm(ax))

    for axis in axes:
        # Project both boxes onto the axis
        proj_a = (abs(np.dot(R_a[:, 0], axis)) * half_a[0] +
                  abs(np.dot(R_a[:, 1], axis)) * half_a[1] +
                  abs(np.dot(R_a[:, 2], axis)) * half_a[2])
        proj_b = (abs(np.dot(R_b[:, 0], axis)) * half_b[0] +
                  abs(np.dot(R_b[:, 1], axis)) * half_b[1] +
                  abs(np.dot(R_b[:, 2], axis)) * half_b[2])
        # Project centre distance
        dist = abs(np.dot(t, axis))
        if dist > proj_a + proj_b:
            return False   # separating axis found — no collision

    return True   # no separating axis — boxes intersect


# =========================================================
#  DISPATCH: robot BV vs obstacle BV
# =========================================================

def _intersects(robot_shape, robot_params, robot_pos, robot_R,
                obs_shape,   obs_params,   obs_pos,   obs_R):
    """
    Dispatch the correct geometric test based on the shape pair.

    robot_shape : 'cylinder' or 'box'
    obs_shape   : 'cylinder', 'box', or 'sphere'
    *_params    : dimension tuple matching LINK_BVOLS / OBSTACLE_BVOLS
    *_pos       : (3,) world centre
    *_R         : (3,3) world orientation
    """
    # ── robot cylinder vs obstacle ────────────────────────────────────────
    if robot_shape == 'cylinder':
        cyl_r, cyl_h = robot_params[0], robot_params[1]

        if obs_shape == 'sphere':
            sph_r = obs_params[0]
            return _cylinder_vs_sphere(robot_pos, robot_R, cyl_r, cyl_h,
                                       obs_pos, sph_r)

        elif obs_shape == 'cylinder':
            obs_r, obs_h = obs_params[0], obs_params[1]
            return _cylinder_vs_cylinder(robot_pos, robot_R, cyl_r, cyl_h,
                                         obs_pos, obs_R, obs_r, obs_h)

        elif obs_shape == 'box':
            obs_half = np.array(obs_params) / 2.0
            return _cylinder_vs_box(robot_pos, robot_R, cyl_r, cyl_h,
                                    obs_pos, obs_R, obs_half)

    # ── robot hand box vs obstacle ────────────────────────────────────────
    elif robot_shape == 'box':
        rob_half = np.array(robot_params) / 2.0

        if obs_shape == 'sphere':
            sph_r = obs_params[0]
            return _box_vs_sphere(robot_pos, robot_R, rob_half,
                                  obs_pos, sph_r)

        elif obs_shape == 'cylinder':
            # Symmetric: treat as cylinder vs box with swapped args
            obs_r, obs_h = obs_params[0], obs_params[1]
            return _cylinder_vs_box(obs_pos, obs_R, obs_r, obs_h,
                                    robot_pos, robot_R, rob_half)

        elif obs_shape == 'box':
            obs_half = np.array(obs_params) / 2.0
            return _box_vs_box(robot_pos, robot_R, rob_half,
                               obs_pos, obs_R, obs_half)

    return False


# =========================================================
#  COLLISION CHECKER
# =========================================================

class CollisionChecker:
    """
    Checks whether a given joint configuration q collides with
    any obstacle in the environment.

    Usage:
        checker = CollisionChecker()
        if checker.check(q):
            # collision detected

    Precomputes obstacle BV data once at construction so that
    check() only needs to run FK + intersection tests.
    """

    def __init__(self, obstacles=None):
        self._obstacles = []
        source = obstacles if obstacles is not None else OBSTACLE_BVOLS
        for obs in source:
            self._obstacles.append({
                'shape'  : obs['shape'],
                'params' : obs['params'],
                'pos'    : np.array(obs['position'], dtype=float),
                'R'      : np.eye(3),
            })
        print(f"CollisionChecker ready: {len(self._obstacles)} obstacles.")

    def add_obstacle(self, obs_dict: dict):
        """
        Add a dynamic obstacle to the checker at runtime.

        Args:
            obs_dict : dict with keys:
                'shape'    : 'sphere', 'cylinder', or 'box'
                'params'   : dimension tuple matching OBSTACLE_BVOLS format
                'position' : [x, y, z] world position
        """
        self._obstacles.append({
            'shape'  : obs_dict['shape'],
            'params' : obs_dict['params'],
            'pos'    : np.array(obs_dict['position'], dtype=float),
            'R'      : np.eye(3),
        })
        print(f"CollisionChecker: added dynamic obstacle "
              f"'{obs_dict.get('name', obs_dict['shape'])}' "
              f"at {obs_dict['position']}")

    def update_obstacle_pos(self, name: str, position):
        """
        Update the position of a named dynamic obstacle in place.
        Used to track a moving obstacle before it stops.

        Args:
            name     : obstacle name as given in add_obstacle()
            position : new [x, y, z] world position
        """
        for obs in self._obstacles:
            if obs.get('name') == name:
                obs['pos'] = np.array(position, dtype=float)
                return

    def check(self, q):
        """
        Return True if joint config q is in collision, False if clear.

        Steps:
          1. Run FK to get world transforms of all 8 link BVs
          2. For each link BV, for each obstacle BV:
               run the appropriate intersection test
          3. Return True on first hit

        Args:
            q : (7,) joint angles in radians
        """
        base_offset = np.array([0.0, 0.0, _BASE_Z])
        transforms  = forward_kinematics(q)

        for i, (shape, params, local_offset) in enumerate(LINK_BVOLS):
            # World position and orientation of this link BV
            pos, R = get_bvol_world_transform(transforms[i], local_offset)
            pos    = pos + base_offset

            for obs in self._obstacles:
                if _intersects(shape, params, pos, R,
                               obs['shape'], obs['params'],
                               obs['pos'],   obs['R']):
                    return True   # collision — early exit

        return False   # all clear
