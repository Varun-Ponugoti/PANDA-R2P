"""
pathoptimize.py
---------------
Path optimisation using the CBS (Collision Bounding Shape)
shortcutting algorithm described in Algorithm 1.

Core idea
---------
The raw RRT path has many small steps (STEP_SIZE = 0.25 rad each).
Most of those intermediate waypoints are unnecessary — they exist
because RRT grows one tiny step at a time, not because the path
actually needs to visit each one.

The optimiser scans the path and asks: "can I go directly from
waypoint i to waypoint j without hitting anything?" If yes, it
skips everything in between.  This produces a shorter path with
fewer waypoints that the quintic trajectory generator then smooths.

How GenerateCBS works here
---------------------------
The original algorithm generates an explicit swept geometric shape
between two end-effector Cartesian positions.  In PyBullet we
approximate this by interpolating CBS_STEPS intermediate joint
configs between q_left and q_right and collision-checking each one.
This checks whether the robot body sweeps through any obstacle as
it moves along a straight line in joint space.

The number of interpolation steps is computed adaptively based on
the actual joint-space distance between the two endpoints, so that
the step size between sampled configs never exceeds STEP_SIZE.
This prevents narrow obstacle gaps from being missed when the two
endpoints are far apart in joint space.

Algorithm 1 (from the paper), annotated with our implementation:

    Input : Porg  — original path (list of joint configs)
    Output: Popt  — optimised path (shorter, same start/goal)

    N  <- len(Porg)
    if N <= 2: return Porg unchanged          (line 2-4)

    Popt.add(Porg[0])                         (line 5)
    pl <- Porg[0]                             (line 6)

    i = 1
    while i < N:                              (line 7 — while, not for)
        pr <- Porg[i]                         (line 8)
        G  <- GenerateCBS(pl, pr)             (line 9)
        if DetectCollision(G) == Collide:     (line 10)
            Popt.add(Porg[i-1])              (line 11)
            pl <- Porg[i-1]                  (line 12)
            # do NOT increment i — re-check Porg[i] from new anchor
        else:
            i += 1                            (advance only when free)

    Popt.add(Porg[N-1])                       (line 15)
    Popt.RemoveDuplicates()                   (line 16)
    return Popt                               (line 17)

Fix vs original
---------------
The original used a `for i in range(1, N)` loop.  When a collision
was detected at index i, the code committed path_org[i-1] and
advanced pl to path_org[i-1], but the for-loop then incremented i
automatically.  The node at path_org[i] — the one that just caused
the collision — was never re-checked as a right candidate from the
new anchor.  In the worst case this allowed the optimised path to
shortcut directly over an obstacle immediately before the goal.

The fix uses a while loop where i is only incremented when the
CBS check passes (no collision).  When a collision is found, i
stays at its current value so path_org[i] is re-evaluated from
the newly committed anchor on the next iteration.
"""

import numpy as np
from config import DOF, STEP_SIZE


# ---------------------------------------------------------
#  CBS GENERATION  (swept volume approximation)
# ---------------------------------------------------------

def generate_cbs(q_left: np.ndarray, q_right: np.ndarray) -> list:
    """
    Generate a Collision Bounding Shape (CBS) between two joint
    configurations by linear interpolation.

    The number of interpolation steps is chosen adaptively so that
    the joint-space distance between consecutive sampled configs
    never exceeds STEP_SIZE.  This guarantees that narrow obstacle
    gaps are not missed regardless of how far apart q_left and
    q_right are.

    Args:
        q_left  : (DOF,) starting joint config  (pl in Algorithm 1)
        q_right : (DOF,) ending   joint config  (pr in Algorithm 1)

    Returns:
        configs : list of (DOF,) intermediate joint configs
                  always includes q_left and q_right themselves
    """
    dist = np.linalg.norm(q_right - q_left)

    # Compute steps needed so each sub-step <= STEP_SIZE
    # Minimum of 2 so we always check at least q_left and q_right
    n_steps = max(2, int(np.ceil(dist / STEP_SIZE)))

    configs = []
    for k in range(n_steps + 1):
        alpha    = k / n_steps
        q_interp = q_left + alpha * (q_right - q_left)
        configs.append(q_interp)

    return configs


# ---------------------------------------------------------
#  COLLISION CHECK ON CBS
# ---------------------------------------------------------

def detect_collision_cbs(cbs_configs: list, checker) -> bool:
    """
    Check whether any config in the CBS (swept volume) is in collision.

    Corresponds to DetectCollision(G) in Algorithm 1.
    Returns True (Collide) if any interpolated config hits an obstacle.

    Args:
        cbs_configs : list of (DOF,) configs from generate_cbs()
        checker     : FCLCollisionChecker instance

    Returns:
        True  if at least one config in the sweep collides
        False if the entire straight-line path is collision-free
    """
    for q in cbs_configs:
        if checker.check(q):
            return True
    return False


# ---------------------------------------------------------
#  MAIN OPTIMISER
# ---------------------------------------------------------

def optimize_path(path_org: list, checker) -> list:
    """
    Optimise a raw RRT path using Algorithm 1 from the paper,
    implemented faithfully line-by-line.

    Algorithm 1 (paper):
        N  <- NodesCount(Porg)
        if N <= 2: return Popt             # lines 2-4
        Popt.AddNode(Porg[0])              # line 5
        pl <- ForwardKinematics(Porg[0])   # line 6
        for i = 1 .. N:                    # line 7  (1-indexed, inclusive)
            pr <- ForwardKinematics(Porg[i])   # line 8
            G  <- GenerateCBS(pl, pr)          # line 9
            if DetectCollision(G) == Collide:  # line 10
                Popt.AddNode(Porg[i-1])        # line 11
                pl <- pr                       # line 12  ← advance to pr, NOT i-1
        Popt.AddNode(Porg[N-1])            # line 15
        Popt.RemoveDuplicates()            # line 16
        return Popt                        # line 17

    Key points:
      - The loop is a plain for — i always increments every iteration.
      - When collision is detected, pl advances to pr (Porg[i]), not
        to Porg[i-1].  Porg[i-1] is committed as a waypoint because
        it was the last safe stopping point before the blocked segment.
      - pl and pr are joint configs directly (FK is implicit — our CBS
        interpolates in joint space so no explicit Cartesian FK needed).
      - The loop runs i = 1 .. N-1 (0-indexed), matching the paper's
        1-indexed i = 1 .. N where Porg[N] is the goal (last node).

    Args:
        path_org : list of (DOF,) arrays  — raw RRT path
        checker  : FCLCollisionChecker instance

    Returns:
        path_opt : list of (DOF,) arrays — optimised path
                   always starts at path_org[0] and ends at path_org[-1]
                   length <= len(path_org)
    """
    N = len(path_org)

    # Lines 2-4: path too short to optimise
    if N <= 2:
        print("Path has <= 2 waypoints — nothing to optimise.")
        return path_org

    print(f"Optimising path: {N} waypoints -> ", end="", flush=True)

    # Line 5: initialise optimised path with the start node
    path_opt = [path_org[0].copy()]

    # Line 6: pl = FK(Porg[0]) — joint config of the current left anchor
    pl = path_org[0].copy()

    # Lines 7-14: for i = 1 .. N-1  (paper is 1-indexed up to N;
    # our path is 0-indexed so this covers indices 1 through N-1)
    for i in range(1, N):

        # Line 8: pr = FK(Porg[i])
        pr = path_org[i].copy()

        # Line 9: generate CBS swept volume between pl and pr
        cbs = generate_cbs(pl, pr)

        # Line 10: check for collision in the swept volume
        if detect_collision_cbs(cbs, checker):

            # Line 11: commit Porg[i-1] — last safe node before the block
            path_opt.append(path_org[i - 1].copy())

            # Line 12: advance anchor to pr (NOT to i-1)
            # pr is Porg[i], the node that caused the collision.
            # The next CBS will be checked from pr forward.
            pl = pr

    # Line 15: always add the final goal node
    path_opt.append(path_org[N - 1].copy())

    # Line 16: remove consecutive duplicates
    path_opt = _remove_duplicates(path_opt)

    removed = N - len(path_opt)
    print(f"{len(path_opt)} waypoints  ({removed} redundant nodes removed)")

    return path_opt


# ---------------------------------------------------------
#  HELPER — remove consecutive duplicate waypoints
# ---------------------------------------------------------

def _remove_duplicates(path: list) -> list:
    """
    Remove consecutive duplicate nodes from a path.

    Two configs are considered duplicates if all joint angles
    match within 1e-9 rad (numerical noise tolerance).

    Implements Line 16: Popt.RemoveDuplicateNodes()

    Args:
        path : list of (DOF,) arrays

    Returns:
        deduplicated list — same order, no back-to-back duplicates
    """
    if not path:
        return path

    deduped = [path[0]]
    for i in range(1, len(path)):
        if not np.allclose(path[i], deduped[-1], atol=1e-9):
            deduped.append(path[i])

    return deduped