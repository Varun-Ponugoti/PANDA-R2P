"""
Contains:
  - Tree data structure
  - random_sample
  - nearest_neighbor
  - steer
  - extend
  - trees_connectable
  - extract_path
  - bidirectional_rrt_connect   (main planner)
  - quintic_coeffs
  - quintic_evaluate
  - generate_quintic_trajectory
"""

import numpy as np
from config import (DOF, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH,
                    STEP_SIZE, MAX_ITER, GOAL_THRESH)

class Tree:
    """
    Stores all nodes and parent pointers for one RRT tree.

    Attributes:
        nodes   : list of np.ndarray, each shape (DOF,)
                  index 0 is always the root (start or goal config)
        parents : list of int
                  parents[i] is the index of the node that created node i
                  the root has parents[0] = -1  (no parent)

    How parent pointers work:
        Every node except the root was created by extend() stepping
        from some existing node. That existing node is stored as the
        parent. To trace the path back to the root, follow:
            i -> parents[i] -> parents[parents[i]] -> ... -> -1 (stop)
    """

    def __init__(self, root: np.ndarray):
        self.nodes   = [root.copy()]
        self.parents = [-1]           # root has no parent

    def add_node(self, config: np.ndarray, parent_idx: int):
        self.nodes.append(config.copy())
        self.parents.append(parent_idx)

    def __len__(self):
        return len(self.nodes)

def random_sample(checker=None, max_attempts: int = 1000) -> np.ndarray:
    for _ in range(max_attempts):
        q = np.random.uniform(JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
        if checker is None or not checker.check(q):
            return q
    return q                               # extend() will reject if in collision


def nearest_neighbor(tree: Tree, sample: np.ndarray) -> int:
    nodes = np.array(tree.nodes)
    diffs = nodes - sample 
    dists = np.linalg.norm(diffs, axis=1)
    return int(np.argmin(dists))          # index of the nearest node in tree.nodes


def steer(q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:

    delta = q_to - q_from
    dist  = np.linalg.norm(delta)

    if dist <= STEP_SIZE:
        return q_to.copy()     # already close enough so returns q_to
    else:
        return q_from + STEP_SIZE * (delta / dist)          # not close enough: returns q_new, new config one step toward q_to


def extend(tree: Tree, q_sample: np.ndarray, checker):
    """
    Steps:
        1. Find nearest existing node in tree to q_sample
        2. Steer one step toward q_sample -> q_new
        3. Collision-check q_new via checker.check(q_new)
        4. If safe, add q_new to tree and report status

    Returns:
        (tree, status) where status is one of:
            'reached'  — q_new landed exactly on q_sample
            'advanced' — q_new added, but not yet at q_sample
            'trapped'  — q_new was in collision, nothing added
    """
    idx_near = nearest_neighbor(tree, q_sample)
    q_near   = tree.nodes[idx_near]
    q_new    = steer(q_near, q_sample)

    if checker.check(q_new):
        return tree, 'trapped'

    tree.add_node(q_new, idx_near)

    if np.linalg.norm(q_new - q_sample) < 1e-6:
        return tree, 'reached'
    return tree, 'advanced'


def trees_connectable(tree_a: Tree, tree_b: Tree):

    nodes_a = np.array(tree_a.nodes)
    nodes_b = np.array(tree_b.nodes)

    # uses numpy broadcasting to compute distance between the pair of nodes in tree in just one operation
    # (Na,1,DOF) - (1,Nb,DOF) -> (Na,Nb,DOF)
    D = np.linalg.norm(
            nodes_a[:, None, :] - nodes_b[None, :, :],
            axis=2)                     # (Na, Nb) pairwise distances

    flat_idx     = np.argmin(D)
    idx_a, idx_b = np.unravel_index(flat_idx, D.shape)

    if D[idx_a, idx_b] < GOAL_THRESH:
        return int(idx_a), int(idx_b)           # indices of the closest pair if connectable

    return None, None


def extract_path(tree_a: Tree, tree_b: Tree,
                 idx_a: int, idx_b: int) -> list:
    """
    tree_a side: walk idx_a -> ... -> root, then reverse
                 gives: root(start) -> ... -> idx_a
    tree_b side: walk idx_b -> ... -> root,
                 gives: idx_b -> ... -> root(goal)

    Final path: start -> ... -> idx_a -> idx_b -> ... -> goal

    """
    path_a = []
    node = idx_a
    while node != -1:
        path_a.append(tree_a.nodes[node])
        node = tree_a.parents[node]
    path_a.reverse() 

    path_b = []
    node = idx_b
    while node != -1:
        path_b.append(tree_b.nodes[node])
        node = tree_b.parents[node]

    return path_a + path_b


def bidirectional_rrt_connect(start: np.ndarray,
                               goal: np.ndarray,
                               checker):
    """
    Each iteration:
        1. Sample q_rand randomly in joint space
        2. Extend tree_a toward q_rand
        3. If not trapped, extend tree_b toward tree_a's newest node
        4. Swap tree_a and tree_b  (so both take turns being the leader)
        5. Check if any node in tree_a is within GOAL_THRESH of tree_b
    """
    tree_start = Tree(start)
    tree_goal  = Tree(goal)

    for i in range(MAX_ITER):

        # Alternate which tree leads each iteration.
        # Even iterations: tree_start extends toward q_rand,
        #                  tree_goal  extends toward newest start node.
        # Odd  iterations: tree_goal  extends toward q_rand,
        #                  tree_start extends toward newest goal node.
        
        if i % 2 == 0:
            tree_lead, tree_follow = tree_start, tree_goal
        else:
            tree_lead, tree_follow = tree_goal, tree_start

        q_rand = random_sample(checker)

        tree_lead, status = extend(tree_lead, q_rand, checker)

        if status != 'trapped':
            q_newest      = tree_lead.nodes[-1]
            tree_follow, _ = extend(tree_follow, q_newest, checker)

        idx_s, idx_g = trees_connectable(tree_start, tree_goal)
        if idx_s is not None:
            path = extract_path(tree_start, tree_goal, idx_s, idx_g)
            print(f"Path found after {i+1} iterations, "
                  f"{len(path)} waypoints.")
            return path

    print(f"No path found within {MAX_ITER} iterations.")
    return None



def quintic_coeffs(q0: np.ndarray, qf: np.ndarray,
                   T: float,
                   v0: np.ndarray = None,
                   vf: np.ndarray = None) -> np.ndarray:
    """
    Compute quintic polynomial coefficients for one segment.
    Assumes zero acceleration at both endpoints (Eq. 13).
    """
    if v0 is None:
        v0 = np.zeros(DOF)
    if vf is None:
        vf = np.zeros(DOF)

    delta = qf - q0
    a0 = q0
    a1 = v0
    a2 = np.zeros(DOF)
    a3 = (10 * delta - (6 * v0 + 4 * vf) * T) / T**3
    a4 = -(15 * delta - (8 * v0 + 7 * vf) * T) / T**4
    a5 = (6 * delta - 3 * (v0 + vf) * T) / T**5
    return np.array([a0, a1, a2, a3, a4, a5])


def quintic_coeffs_full(q0, qf, T, v0=None, vf=None, acc0=None, accf=None):
    """
    Quintic with full boundary conditions including acceleration.

    Paper Eq. 14 — used for the reaction segment when switching
    to a new trajectory from the robot's current moving state:
        Q₁ = Qc,  V₁ = Vc,  A₁ = Ac,  T₁ = Tr

    Boundary conditions:
        q(0) = q0,   q̇(0) = v0,   q̈(0) = acc0
        q(T) = qf,   q̇(T) = vf,   q̈(T) = accf

    Returns (6, DOF) coefficient array.
    """
    if v0 is None:   v0 = np.zeros(DOF)
    if vf is None:   vf = np.zeros(DOF)
    if acc0 is None: acc0 = np.zeros(DOF)
    if accf is None: accf = np.zeros(DOF)

    a0 = np.array(q0, dtype=float)
    a1 = np.array(v0, dtype=float)
    a2 = np.array(acc0, dtype=float) / 2.0

    # Remaining unknowns from 3 end-boundary equations
    h  = np.array(qf, dtype=float) - a0 - a1 * T - a2 * T**2
    dv = np.array(vf, dtype=float) - a1 - 2 * a2 * T
    da = np.array(accf, dtype=float) - 2 * a2

    M = np.array([
        [    T**3,     T**4,     T**5],
        [3 * T**2, 4 * T**3, 5 * T**4],
        [6 * T,   12 * T**2, 20 * T**3],
    ])

    # Solve for each joint (M is the same for all joints)
    rhs = np.stack([h, dv, da], axis=0)  # (3, DOF)
    sol = np.linalg.solve(M, rhs)        # (3, DOF)
    a3, a4, a5 = sol[0], sol[1], sol[2]

    return np.array([a0, a1, a2, a3, a4, a5])


def quintic_evaluate(coeffs: np.ndarray, t: float):
    """
    Evaluate quintic polynomial at time t.

    Returns (position, velocity, acceleration) — all (DOF,).
    """
    a0, a1, a2, a3, a4, a5 = coeffs

    q   = a0 + a1*t +   a2*t**2 +    a3*t**3 +    a4*t**4 +  a5*t**5
    qd  =      a1   + 2*a2*t    +  3*a3*t**2 +  4*a4*t**3 + 5*a5*t**4
    qdd =             2*a2      +  6*a3*t    + 12*a4*t**2 + 20*a5*t**3

    return q, qd, qdd


def _compute_node_velocities(path: list, seg_durations) -> list:
    """
    Compute velocity at each waypoint per the paper's Eq. 13.

    Rules:
        V₁ = 0                    (start at rest)
        Vₘ = 0                    (end at rest)

        For interior node i, joint k:
            V̄_in  = (Qᵢ - Qᵢ₋₁) / Tᵢ₋₁   (incoming avg velocity)
            V̄_out = (Qᵢ₊₁ - Qᵢ) / Tᵢ     (outgoing avg velocity)

            If same direction:  Vᵢᵏ = (V̄_in + V̄_out) / 2
            If reversal:        Vᵢᵏ = 0

    Args:
        path          : list of (DOF,) joint configs
        seg_durations : list of float (one per segment) or single float

    Returns:
        velocities : list of (DOF,) velocity arrays, one per node
    """
    m = len(path)
    vels = [np.zeros(DOF) for _ in range(m)]

    # Handle single duration (backward compat)
    if isinstance(seg_durations, (int, float)):
        seg_durations = [seg_durations] * (m - 1)

    for i in range(1, m - 1):
        q_prev = np.array(path[i - 1])
        q_curr = np.array(path[i])
        q_next = np.array(path[i + 1])

        T_in  = seg_durations[i - 1]
        T_out = seg_durations[i]

        v_in  = (q_curr - q_prev) / T_in
        v_out = (q_next - q_curr) / T_out

        v_node = np.zeros(DOF)
        for k in range(DOF):
            if v_in[k] * v_out[k] > 0:
                v_node[k] = (v_in[k] + v_out[k]) / 2.0

        vels[i] = v_node

    return vels


def _compute_segment_durations(path, seg_duration):
    """
    Compute per-segment durations proportional to joint-space distance.

    Short segments (from densification) get short durations.
    Long segments get long durations. Total time is preserved
    relative to what a uniform seg_duration would give for the
    original path distance.

    Args:
        path         : list of (DOF,) joint configs
        seg_duration : base duration in seconds (used as reference)

    Returns:
        durations : list of float, one per segment
    """
    n_segs = len(path) - 1
    if n_segs <= 0:
        return []

    # Compute joint-space distance of each segment
    dists = []
    for i in range(n_segs):
        d = np.linalg.norm(np.array(path[i + 1]) - np.array(path[i]))
        dists.append(d)

    total_dist = sum(dists)
    if total_dist < 1e-10:
        return [seg_duration] * n_segs

    # Total time = n_segs * seg_duration (what uniform timing would give)
    # Distribute proportionally to distance, with a minimum
    total_time = n_segs * seg_duration
    min_dur = 0.05   # 50ms minimum to prevent jitter

    durations = []
    for d in dists:
        t = max(min_dur, (d / total_dist) * total_time)
        durations.append(t)

    return durations


def generate_quintic_trajectory(path: list,
                                 seg_duration: float = 1.0,
                                 hz: int = 240):
    """
    Convert waypoints into a smooth trajectory using quintic
    polynomials with the paper's Eq. 13 boundary conditions
    and adaptive per-segment durations.

    Args:
        path         : list of (DOF,) arrays
        seg_duration : base duration per segment (scaled by distance)
        hz           : samples per second

    Returns:
        positions, velocities, accelerations — each a list of (DOF,)
    """
    positions      = []
    velocities     = []
    accelerations  = []

    dt = 1.0 / hz

    # Adaptive durations based on segment length
    seg_durations = _compute_segment_durations(path, seg_duration)

    # Compute node velocities per Eq. 13 (using adaptive durations)
    node_vels = _compute_node_velocities(path, seg_durations)

    for i in range(len(path) - 1):
        q0 = np.array(path[i])
        qf = np.array(path[i + 1])
        v0 = node_vels[i]
        vf = node_vels[i + 1]
        T  = seg_durations[i]

        n_steps = max(1, int(T / dt))
        coeffs = quintic_coeffs(q0, qf, T, v0, vf)

        for step in range(n_steps):
            t = step * dt
            q, qd, qdd = quintic_evaluate(coeffs, t)
            positions.append(q)
            velocities.append(qd)
            accelerations.append(qdd)

    # Final waypoint
    positions.append(np.array(path[-1]).copy())
    velocities.append(np.zeros(DOF))
    accelerations.append(np.zeros(DOF))

    return positions, velocities, accelerations


def generate_switch_trajectory(Qc, Vc, Ac, remaining_path,
                                reaction_time=0.5,
                                seg_duration=1.0,
                                hz=240):
    """
    Generate a trajectory that switches from the robot's current
    moving state into a new path.  Implements paper Eq. 14:

        Q₁ = Qc,  V₁ = Vc,  A₁ = Ac,  T₁ = Tr
        Qᵢ = remaining_path[i-1]    (i >= 2)

    The first segment (reaction segment) uses quintic_coeffs_full
    to preserve position, velocity, AND acceleration continuity.
    Subsequent segments use the normal Eq. 13 boundary conditions.

    Args:
        Qc              : (DOF,) current position
        Vc              : (DOF,) current velocity
        Ac              : (DOF,) current acceleration
        remaining_path  : list of (DOF,) — waypoints to reach
                          remaining_path[0] is the next target node
        reaction_time   : Tr — duration of the first (reaction) segment
        seg_duration    : duration for subsequent segments
        hz              : samples per second

    Returns:
        positions, velocities, accelerations — each a list of (DOF,)
    """
    if len(remaining_path) < 1:
        return [Qc], [Vc], [Ac]

    dt = 1.0 / hz
    positions = []
    velocities = []
    accelerations = []

    # Build the full path: [Qc] + remaining_path
    full_path = [np.array(Qc, dtype=float)] + \
                [np.array(wp, dtype=float) for wp in remaining_path]

    # Compute durations: reaction_time for first segment, adaptive for rest
    if len(full_path) > 2:
        rest_durations = _compute_segment_durations(
            full_path[1:], seg_duration)
        seg_durations = [reaction_time] + rest_durations
    else:
        seg_durations = [reaction_time]

    # Compute Eq. 13 node velocities for the full path
    node_vels = _compute_node_velocities(full_path, seg_durations)

    # Override: first node uses the actual current velocity
    node_vels[0] = np.array(Vc, dtype=float)

    # ── Reaction segment (Eq. 14): Qc → remaining_path[0] ──
    # Uses full boundary conditions including current acceleration
    Tr = seg_durations[0]
    qf = full_path[1]
    vf = node_vels[1]
    n_steps = max(1, int(Tr / dt))

    coeffs = quintic_coeffs_full(
        Qc, qf, Tr,
        v0=Vc, vf=vf,
        acc0=Ac, accf=np.zeros(DOF))

    for step in range(n_steps):
        t = step * dt
        q, qd, qdd = quintic_evaluate(coeffs, t)
        positions.append(q)
        velocities.append(qd)
        accelerations.append(qdd)

    # ── Remaining segments: normal Eq. 13 ────────────────────
    for i in range(1, len(full_path) - 1):
        q0 = full_path[i]
        qf = full_path[i + 1]
        v0 = node_vels[i]
        vf = node_vels[i + 1]
        T = seg_durations[i]
        n_steps = max(1, int(T / dt))

        coeffs = quintic_coeffs(q0, qf, T, v0, vf)

        for step in range(n_steps):
            t = step * dt
            q, qd, qdd = quintic_evaluate(coeffs, t)
            positions.append(q)
            velocities.append(qd)
            accelerations.append(qdd)

    # Final waypoint at rest
    positions.append(np.array(full_path[-1]).copy())
    velocities.append(np.zeros(DOF))
    accelerations.append(np.zeros(DOF))

    return positions, velocities, accelerations
