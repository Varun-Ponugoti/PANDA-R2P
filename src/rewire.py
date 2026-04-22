"""
rewire.py
---------
Geometry-based local path rewiring for dynamic obstacles.

When the bounding volume of the dynamic sphere intersects one or
more path cylinder bounding volumes, this module:

  1. Checks every path cylinder against the sphere BV using
     _cylinder_vs_sphere from collision.py (equations 4-8).

  2. Finds the first and last colliding cylinder indices.

  3. Identifies anchor points — the DISTAL nodes of the adjacent
     cylinders on each side:
       anchor_start = samples[first_colliding - 1]   (start of cylinder before)
       anchor_goal  = samples[last_colliding  + 2]   (end   of cylinder after)

     So if cylinder i collides:
       - we step one cylinder back  → its start node = samples[i-1]
       - we step one cylinder ahead → its end   node = samples[i+2]

  4. Runs local BiRRT between the two anchor joint configs
     (taken directly from q_samples at the cylinder node indices)
     with a reduced step size to thread around the sphere.

  5. Splices using cylinder node q_samples:
       prefix = q_samples[:start_node+1]
               + local_path[1:-1]
               + q_samples[goal_node:]

No new full path is generated — only the gap between the two
anchor cylinder nodes is replanned.
"""

import numpy as np
import pybullet as p

from collision      import _cylinder_vs_sphere
from birrt          import (Tree, extend, trees_connectable,
                             extract_path, random_sample)
from boundingvolume import (_PATH_CYL_RADIUS, _segment_rotation,
                             forward_kinematics)
import config as _cfg

# Reduced step size for local replanning
_LOCAL_STEP  = 0.08   # rad  (global is 0.25)
_BASE_Z      = 0.44   # robot base z in world frame


# =========================================================
#  CYLINDER GEOMETRY HELPERS  (equations 4-8)
# =========================================================

def _cylinder_geometry(Pi, Pi1):
    """
    Compute cylinder centre, rotation R, and length for segment Pi->Pi+1.

    Returns:
        centre : (3,) midpoint
        R      : (3,3) rotation mapping world-z onto segment axis
        length : float
    """
    Pi  = np.array(Pi,  dtype=float)
    Pi1 = np.array(Pi1, dtype=float)
    vi  = Pi1 - Pi
    length = np.linalg.norm(vi)
    if length < 1e-9:
        return (Pi + Pi1) / 2.0, np.eye(3), 0.0
    R = _segment_rotation(vi / length)
    return (Pi + Pi1) / 2.0, R, length


# =========================================================
#  COLLISION CHECK — sphere BV vs all path cylinders
# =========================================================

def check_path_collision(samples, sphere_pos, sphere_radius):
    """
    Test the sphere bounding volume against every path cylinder.

    samples       : list of (3,) EE positions (N+1 nodes for N cylinders)
    sphere_pos    : (3,) current sphere centre
    sphere_radius : float — sphere BV radius

    Returns:
        colliding_indices : list of cylinder indices that collide
                            (empty if no collision)
    """
    sphere_pos = np.array(sphere_pos, dtype=float)
    colliding  = []

    for i in range(len(samples) - 1):
        centre, R, length = _cylinder_geometry(samples[i], samples[i+1])
        if length < 1e-9:
            continue
        if _cylinder_vs_sphere(centre, R, _PATH_CYL_RADIUS, length,
                               sphere_pos, sphere_radius):
            colliding.append(i)

    return colliding


# =========================================================
#  FIND ANCHOR POINTS
# =========================================================

def find_anchors(colliding_indices, samples, q_samples):
    """
    Given the list of colliding cylinder indices, return the anchor
    joint configs directly from the cylinder node joint configs.

    Rule (from the paper):
      The distal nodes of the ADJACENT cylinders on each side
      become the anchor points.

      If cylinder i is the first colliding:
        anchor_start = q_samples[max(0, i-1)]   (start node of prev cylinder)
      If cylinder j is the last colliding:
        anchor_goal  = q_samples[min(N, j+2)]   (end node of next cylinder)

    No IK needed — joint configs at every cylinder node are already
    stored in q_samples from build_path_bvol interpolation.

    Args:
        colliding_indices : list of ints — colliding cylinder indices
        samples           : list of (3,) EE positions at each node
        q_samples         : list of (DOF,) joint configs at each node

    Returns:
        (q_anchor_start, q_anchor_goal,
         anchor_start_node_idx, anchor_goal_node_idx)
        or (None, None, None, None) if anchors are at path boundaries
    """
    first = colliding_indices[0]
    last  = colliding_indices[-1]
    N     = len(q_samples) - 1   # number of cylinder nodes - 1

    # Distal node of the cylinder BEFORE the first colliding one
    start_node = max(0, first - 1)
    # Distal node of the cylinder AFTER the last colliding one
    goal_node  = min(N, last + 2)

    print(f"Rewire: colliding cylinders [{first}..{last}]")
    print(f"  anchor_start: cylinder node {start_node}  "
          f"pos={np.array(samples[start_node]).round(3)}")
    print(f"  anchor_goal:  cylinder node {goal_node}   "
          f"pos={np.array(samples[goal_node]).round(3)}")

    if start_node >= goal_node:
        goal_node = min(start_node + 1, N)

    if start_node >= N:
        print("  Anchor start is at end of path — no rewire needed.")
        return None, None, None, None

    q_anchor_start = np.array(q_samples[start_node], dtype=float)
    q_anchor_goal  = np.array(q_samples[goal_node],  dtype=float)

    return q_anchor_start, q_anchor_goal, start_node, goal_node


# =========================================================
#  LOCAL BiRRT  (reduced step size)
# =========================================================

def _local_birrt(q_start, q_goal, checker, max_iter=3000):
    """
    BiRRT between two anchor configs at reduced step size.
    Temporarily patches config.STEP_SIZE and restores it after.
    """
    original       = _cfg.STEP_SIZE
    _cfg.STEP_SIZE = _LOCAL_STEP
    try:
        tree_s = Tree(q_start)
        tree_g = Tree(q_goal)

        for i in range(max_iter):
            if i % 2 == 0:
                tl, tf = tree_s, tree_g
            else:
                tl, tf = tree_g, tree_s

            q_rand    = random_sample(checker)
            tl, status = extend(tl, q_rand, checker)

            if status != 'trapped':
                tf, _ = extend(tf, tl.nodes[-1], checker)

            idx_s, idx_g = trees_connectable(tree_s, tree_g)
            if idx_s is not None:
                path = extract_path(tree_s, tree_g, idx_s, idx_g)
                print(f"  Local BiRRT: found in {i+1} iters "
                      f"({len(path)} waypoints)")
                return path

        print("  Local BiRRT: failed.")
        return None
    finally:
        _cfg.STEP_SIZE = original


# =========================================================
#  MAIN ENTRY POINT
# =========================================================

def rewire(path_opt, samples, q_samples, sphere_pos, sphere_radius, checker):
    """
    Full local path rewiring triggered when the sphere BV collides
    with any path cylinder BV.

    Anchor configs come directly from q_samples (joint configs at each
    cylinder node) — no mapping back to path_opt needed.

    Args:
        path_opt      : list of (DOF,) — full original optimised path
        samples       : list of (3,)   — EE positions at each cylinder node
        q_samples     : list of (DOF,) — joint configs at each cylinder node
        sphere_pos    : (3,)  — current sphere centre
        sphere_radius : float — sphere BV radius
        checker       : CollisionChecker (sphere already registered)

    Returns:
        rewired path (list of (DOF,)) if collision detected and replanned
        original q_samples            if no collision or replanning failed
    """
    # Step 1: check which cylinders collide
    colliding = check_path_collision(samples, sphere_pos, sphere_radius)

    if not colliding:
        return path_opt

    print("\n" + "="*50)
    print("  Path rewiring triggered")
    print("="*50)

    # Step 2: find anchor joint configs from cylinder node q_samples
    q_start, q_goal, start_node, goal_node = find_anchors(
        colliding, samples, q_samples)

    if q_start is None:
        return path_opt

    # Step 3: local BiRRT between the two anchor cylinder node configs
    local_path = _local_birrt(q_start, q_goal, checker)

    if local_path is None:
        print("  Rewire failed — keeping original path.")
        return path_opt

    # Step 4: splice using the original path_opt for prefix/suffix.
    #
    # The anchor cylinder nodes give us joint configs q_start and q_goal.
    # We find the closest waypoints in path_opt to these configs, then:
    #   prefix = path_opt up to and including anchor_start waypoint
    #   middle = local BiRRT path between the two cylinder node configs
    #   suffix = path_opt from anchor_goal waypoint onward
    #
    # This attaches the full original path before and after the
    # rewired section — no path is lost.
    anchor_start_idx = _nearest_in_path(q_start, path_opt)
    anchor_goal_idx  = _nearest_in_path(q_goal,  path_opt)

    if anchor_start_idx >= anchor_goal_idx:
        anchor_goal_idx = min(anchor_start_idx + 1, len(path_opt) - 1)

    prefix  = path_opt[: anchor_start_idx + 1]
    middle  = local_path[1:-1]
    suffix  = path_opt[anchor_goal_idx :]
    rewired = prefix + middle + suffix

    print(f"  Splice: path_opt[0..{anchor_start_idx}] + "
          f"{len(middle)} new nodes + "
          f"path_opt[{anchor_goal_idx}..{len(path_opt)-1}]")
    print(f"  Result: {len(path_opt)} -> {len(rewired)} waypoints")
    print("="*50 + "\n")
    return rewired


def _nearest_in_path(q_target, path):
    """Return index of the closest joint config in path to q_target."""
    q_target = np.array(q_target)
    best_idx  = 0
    best_dist = np.inf
    for i, q in enumerate(path):
        d = np.linalg.norm(np.array(q) - q_target)
        if d < best_dist:
            best_dist = d
            best_idx  = i
    return best_idx