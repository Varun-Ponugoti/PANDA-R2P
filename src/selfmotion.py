"""
selfmotion.py
─────────────
Online collision avoidance via arm-angle self-motion.

Implements Section 4.2 of:
    Li et al., "Hybrid Trajectory Replanning-Based Dynamic Obstacle
    Avoidance for Physical Human-Robot Interaction", JIRS 2021.

The paper targets a 7-DoF S-R-S (shoulder-revolute-shoulder) robot
(Walker2) where the arm angle ψ parameterises the redundancy for a
given EE pose, and an analytical IK from [39] maps (EE_pose, ψ) → q.

The Franka Panda is NOT S-R-S, so there is no closed-form
(EE_pose, ψ) → q.  We adapt the paper's algorithm using PyBullet's
numerical IK solver:
  - Rotate the elbow to a target position via Rodrigues rotation
  - Seed PyBullet IK near the rotated configuration
  - Accept the result if it preserves EE pose and is collision-free

This is the "Verify" function in the paper's Algorithm 2.

Paper's 5 Steps (Section 4.2)
─────────────────────────────
  Step 1 — Online Collision Detection      → check_link_collisions()
  Step 2 — Calculate Initial Arm Angle     → compute_arm_angle()
  Step 3 — Determine Rotation Direction    → determine_rotation_direction()
  Step 4 — Find Alternative Arm Angle      → find_alternative_config()  [Algorithm 2]
  Step 5 — Path Update                     → replan_node()

Paper's parameters (Section 6): Δψʳ = 15°, N = 30
"""

import numpy as np
import pybullet as pb

from config import (DOF, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH,
                    PANDA_JOINT_INDICES)
from boundingvolume import (forward_kinematics, LINK_BVOLS,
                            get_bvol_world_transform, set_joint_angles)
from collision import _intersects

_BASE_Z = 0.44   # robot base height (TABLE_SURFACE_Z)
_JOINT_RANGE = JOINT_LIMITS_HIGH - JOINT_LIMITS_LOW


# ═════════════════════════════════════════════════════════
#  STEP 1 — ONLINE COLLISION DETECTION  (Section 4.2 ¶1)
#
#  "The geometric CBVs are generated for the robot using
#   the method described in Section 3.2, whereupon
#   collisions of obstacles with the upper and forearms
#   during motion are detected in real time."
#
#  "It is worth noting that the diameters of real-time
#   CBVs are set larger to ensure timely avoidance."
# ═════════════════════════════════════════════════════════

def check_link_collisions(q, checker, scale=1.0):
    """
    Check whether any robot link BVol collides with any obstacle.

    Args:
        q       : (7,) joint config
        checker : CollisionChecker instance
        scale   : BVol inflation factor for early detection.
                  Paper recommends > 1.0 for runtime (e.g. 1.3).
                  Planning uses 1.0 (tight fit).

    Returns:
        list of colliding link indices (empty = clear),
        position of first colliding obstacle (or None)
    """
    base_offset = np.array([0.0, 0.0, _BASE_Z])
    transforms = forward_kinematics(q)
    colliding = []
    obs_pos = None

    for i, (shape, params, local_offset) in enumerate(LINK_BVOLS):
        pos, R = get_bvol_world_transform(transforms[i], local_offset)
        pos = pos + base_offset

        # Scale the BVol dimensions for early detection
        if scale != 1.0:
            scaled_params = tuple(p * scale for p in params)
        else:
            scaled_params = params

        for obs in checker._obstacles:
            if _intersects(shape, scaled_params, pos, R,
                           obs['shape'], obs['params'],
                           obs['pos'], obs['R']):
                colliding.append(i)
                if obs_pos is None:
                    obs_pos = np.array(obs['pos'], dtype=float)
                break

    return colliding, obs_pos


# ═════════════════════════════════════════════════════════
#  STEP 2 — ARM ANGLE  (Eq. 10)
#
#  "The arm angle ψ is defined as the angle between the
#   arm plane, which is spanned by the shoulder, elbow
#   and wrist, and the reference plane."
#
#  ψ = arctan2(ŵᵀ(V × p), Vᵀp)
#
#  For the Panda, we define:
#    S = joint 0 origin (shoulder)
#    E = joint 3 origin (elbow)
#    W = joint 5 origin (wrist)
#    V = S→W axis (unit)
#    reference = world-X projected perpendicular to V
# ═════════════════════════════════════════════════════════

def _get_SEW(q):
    """Shoulder, Elbow, Wrist positions in robot base frame."""
    T = forward_kinematics(q)
    return T[0][:3, 3], T[3][:3, 3], T[5][:3, 3]


def compute_arm_angle(q):
    """
    Compute the arm angle ψ for joint config q.

    ψ is the angle of the elbow around the S→W axis,
    measured from a reference direction (world-X projected
    onto the plane perpendicular to S→W).
    """
    S, E, W = _get_SEW(q)

    sw = W - S
    sw_len = np.linalg.norm(sw)
    if sw_len < 1e-10:
        return 0.0
    V = sw / sw_len

    # Elbow projection perpendicular to S→W axis
    se = E - S
    se_perp = se - np.dot(se, V) * V
    n = np.linalg.norm(se_perp)
    if n < 1e-10:
        return 0.0
    e_hat = se_perp / n

    # Reference direction: world-X projected perpendicular to V
    x_w = np.array([1.0, 0.0, 0.0])
    ref = x_w - np.dot(x_w, V) * V
    rn = np.linalg.norm(ref)
    if rn < 1e-10:
        ref = np.array([0.0, 1.0, 0.0])
        ref = ref - np.dot(ref, V) * V
        rn = np.linalg.norm(ref)
    ref = ref / rn

    return float(np.arctan2(np.dot(e_hat, np.cross(V, ref)),
                             np.dot(e_hat, ref)))


# ═════════════════════════════════════════════════════════
#  STEP 3 — ROTATION DIRECTION  (Eq. 11)
#
#  "The arm plane divides arm CBVs into upper and lower
#   parts. Once one of them detects a collision, the
#   rotation direction u_ψ can be determined as ŵ or −ŵ."
# ═════════════════════════════════════════════════════════

def determine_rotation_direction(q, obs_pos_world):
    """
    Determine which way to rotate the arm angle to move
    the elbow AWAY from the obstacle.

    The arm plane (S-E-W) has a normal vector. If the
    obstacle is on the positive side, rotate negative
    (and vice versa) so the elbow swings away.

    Returns +1.0 or -1.0.
    """
    S, E, W = _get_SEW(q)
    obs_local = obs_pos_world - np.array([0.0, 0.0, _BASE_Z])

    normal = np.cross(E - S, W - S)
    n_len = np.linalg.norm(normal)
    if n_len < 1e-10:
        return +1.0
    normal = normal / n_len

    # If obstacle is on the positive side of the arm plane,
    # rotate in the negative direction (away from obstacle)
    if np.dot(obs_local - S, normal) > 0:
        return -1.0
    else:
        return +1.0


# ═════════════════════════════════════════════════════════
#  VERIFY FUNCTION  (Algorithm 2, used in lines 3 and 10)
#
#  "The two-step Verify function including inverse
#   kinematics verification and collision detection is
#   used to check the feasibility of ψ'."
#
#  For S-R-S: analytical IK from [39]
#  For Panda: PyBullet numerical IK with elbow-biased seeds
# ═════════════════════════════════════════════════════════

def _rotate_elbow(S, E, W, delta_psi):
    """Rotate point E around the S→W axis by delta_psi (Rodrigues)."""
    sw = W - S
    sw_len = np.linalg.norm(sw)
    if sw_len < 1e-10:
        return E.copy()
    V = sw / sw_len
    r = E - S
    c, s = np.cos(delta_psi), np.sin(delta_psi)
    return S + r * c + np.cross(V, r) * s + V * np.dot(V, r) * (1 - c)


def _get_ee_pose_pb(robot_id, q):
    """Get EE world (position, orientation_quat) via PyBullet FK."""
    saved = [pb.getJointState(robot_id, j)[0] for j in PANDA_JOINT_INDICES]
    try:
        for idx, j in enumerate(PANDA_JOINT_INDICES):
            pb.resetJointState(robot_id, j, q[idx])
        state = pb.getLinkState(robot_id, 11)
        return np.array(state[4]), np.array(state[5])
    finally:
        for idx, j in enumerate(PANDA_JOINT_INDICES):
            pb.resetJointState(robot_id, j, saved[idx])


_MOVABLE_JOINTS = None  # cached on first use
_MOVABLE_COL_MAP = None

def _compute_jacobian_fast(robot_id, q):
    """
    Compute 6×7 Jacobian WITHOUT save/restore (caller manages state).
    Caches movable joint list on first call.
    """
    global _MOVABLE_JOINTS, _MOVABLE_COL_MAP

    # Set robot state
    for idx, j in enumerate(PANDA_JOINT_INDICES):
        pb.resetJointState(robot_id, j, q[idx])

    # Cache movable joint indices on first call
    if _MOVABLE_JOINTS is None:
        num_joints = pb.getNumJoints(robot_id)
        _MOVABLE_JOINTS = [j for j in range(num_joints)
                           if pb.getJointInfo(robot_id, j)[2] != pb.JOINT_FIXED]
        _MOVABLE_COL_MAP = [
            {j: i for i, j in enumerate(_MOVABLE_JOINTS)}[pj]
            for pj in PANDA_JOINT_INDICES]

    q_full = [pb.getJointState(robot_id, j)[0] for j in _MOVABLE_JOINTS]
    qd_zero = [0.0] * len(_MOVABLE_JOINTS)

    jac_pos, jac_rot = pb.calculateJacobian(
        robot_id, 11, [0.0, 0.0, 0.0],
        q_full, qd_zero, qd_zero)

    J_pos = np.array(jac_pos)[:, _MOVABLE_COL_MAP]
    J_rot = np.array(jac_rot)[:, _MOVABLE_COL_MAP]
    return np.vstack([J_pos, J_rot])


def _compute_psi_gradient(q, eps=1e-4):
    """
    Numerical gradient of arm angle ψ with respect to joint angles.
    Returns (7,) array ∂ψ/∂q.
    """
    grad = np.zeros(DOF)
    for j in range(DOF):
        q_plus = q.copy()
        q_minus = q.copy()
        q_plus[j] += eps
        q_minus[j] -= eps
        # Clamp to joint limits
        q_plus[j] = min(q_plus[j], JOINT_LIMITS_HIGH[j])
        q_minus[j] = max(q_minus[j], JOINT_LIMITS_LOW[j])
        grad[j] = (compute_arm_angle(q_plus) - compute_arm_angle(q_minus)) \
                   / (q_plus[j] - q_minus[j] + 1e-12)
    return grad


def _solve_nullspace(q_orig, delta_psi, robot_id,
                     step_size=0.04, max_steps=150):
    """
    Move along the Jacobian null space to change the arm angle
    by delta_psi while keeping the EE pose exactly fixed.
    """
    q = q_orig.copy()
    psi_start = compute_arm_angle(q_orig)
    psi_target = psi_start + delta_psi
    direction = np.sign(delta_psi)

    ee_pos_orig, ee_orn_orig = _get_ee_pose_pb(robot_id, q_orig)

    saved = [pb.getJointState(robot_id, j)[0] for j in PANDA_JOINT_INDICES]
    pb.configureDebugVisualizer(pb.COV_ENABLE_RENDERING, 0)

    try:
        for step in range(max_steps):
            psi_now = compute_arm_angle(q)
            psi_remaining = psi_target - psi_now

            if abs(psi_remaining) < np.radians(1.0):
                break

            if step == 25:
                progress = abs(compute_arm_angle(q) - psi_start)
                if progress < np.radians(2.0):
                    break

            # Jacobian + null-space projector
            J = _compute_jacobian_fast(robot_id, q)
            try:
                J_pinv = np.linalg.pinv(J)
                N = np.eye(DOF) - J_pinv @ J
            except np.linalg.LinAlgError:
                break

            grad_psi = _compute_psi_gradient(q)
            dq = N @ grad_psi
            dq_norm = np.linalg.norm(dq)
            if dq_norm < 1e-8:
                break

            dq = dq / dq_norm
            alpha = min(step_size, abs(psi_remaining) * 0.5)
            q_new = q + direction * alpha * dq
            q_new = np.clip(q_new, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)

            # EE drift check every 5 steps (expensive PyBullet FK)
            if step % 5 == 0:
                ee_pos_new, ee_orn_new = _get_ee_pose_pb(robot_id, q_new)
                pos_err = np.linalg.norm(ee_pos_new - ee_pos_orig)
                orn_err = 1.0 - min(abs(np.dot(ee_orn_new, ee_orn_orig)), 1.0)
                if pos_err > 0.02 or orn_err > 0.08:
                    alpha *= 0.5
                    q_new = q + direction * alpha * dq / dq_norm
                    q_new = np.clip(q_new, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
                    ee_pos_new, _ = _get_ee_pose_pb(robot_id, q_new)
                    if np.linalg.norm(ee_pos_new - ee_pos_orig) > 0.02:
                        break

            q = q_new

        # Final EE check
        ee_pos_final, ee_orn_final = _get_ee_pose_pb(robot_id, q)
        pos_err = np.linalg.norm(ee_pos_final - ee_pos_orig)
        orn_err = 1.0 - min(abs(np.dot(ee_orn_final, ee_orn_orig)), 1.0)

        if pos_err > 0.02 or orn_err > 0.08:
            return None

        psi_final = compute_arm_angle(q)
        psi_change = abs(psi_final - psi_start)
        if psi_change < np.radians(3.0):
            return None

        return q

    finally:
        for idx, j in enumerate(PANDA_JOINT_INDICES):
            pb.resetJointState(robot_id, j, saved[idx])
        pb.configureDebugVisualizer(pb.COV_ENABLE_RENDERING, 1)


def _verify(q_orig, psi_new, checker, robot_id):
    """
    Paper's Verify(p_t, ψ') — two-step check:
      1. IK verification: can we find valid q for (EE_pose, ψ')?
      2. Collision detection: is q collision-free?

    Args:
        q_orig   : (7,) original joint config at the target node
        psi_new  : desired arm angle
        checker  : CollisionChecker
        robot_id : PyBullet robot id

    Returns:
        (7,) new joint config, or None if infeasible
    """
    psi_orig = compute_arm_angle(q_orig)
    delta_psi = psi_new - psi_orig

    # Step 1: IK verification (null-space projection)
    q_new = _solve_nullspace(q_orig, delta_psi, robot_id)
    if q_new is None:
        return None

    # Step 2: Collision detection (both EE-level and link-level)
    if checker.check(q_new):
        return None
    hits, _ = check_link_collisions(q_new, checker)
    if hits:
        return None

    return q_new


# ═════════════════════════════════════════════════════════
#  STEP 4 — ALGORITHM 2: Alternative arm angle sampling
#
#  Input:  ψ, Δψʳ, u_ψ, q, N
#  Output: ψ' (or None)
#
#  1  p_t ← FK(q)
#  2  ψ_r ← UpdateArmAngle(ψ, Δψʳ, u_ψ)
#  3  if Verify(p_t, ψ_r) = Infeasible then return null
#  4  Ω = ∅
#  5  for i = 1..N do
#  6      Δψ ← RandomSample(Δψʳ, 2·Δψʳ)
#  7      ψ' ← UpdateArmAngle(ψ, Δψ, u_ψ)
#  8      if Verify(p_t, ψ') = Feasible then
#  9          Ω.PushBack(ψ')
# 10  ψ' ← Ω.Extremum()    // largest |Δψ|
# 11  return ψ'
#
#  Paper parameters: Δψʳ = 15°, N = 30
# ═════════════════════════════════════════════════════════

def find_alternative_config(
    q_orig,
    direction,
    checker,
    robot_id,
    delta_psi_ref=np.radians(15),
    max_samples=10,
):
    """
    Algorithm 2: find a collision-free config by rotating the arm angle.

    Follows the paper line-by-line:
      - Line 2: compute reference arm angle ψ_r
      - Line 3: verify reference — if infeasible, return None
      - Lines 5-9: sample N random angles in [Δψʳ, 2·Δψʳ], verify each
      - Line 10: return the feasible solution with the largest rotation

    Args:
        q_orig        : (7,) joint config at the target node
        direction     : +1.0 or -1.0 (from Step 3)
        checker       : CollisionChecker
        robot_id      : PyBullet robot id
        delta_psi_ref : Δψʳ in radians (paper: 15°)
        max_samples   : N (paper: 30)

    Returns:
        (7,) new joint config, or None if no feasible alternative
    """
    psi_orig = compute_arm_angle(q_orig)

    # ── Line 2: reference arm angle ──────────────────────
    psi_ref = psi_orig + direction * delta_psi_ref

    # ── Line 3: verify reference ─────────────────────────
    q_ref = _verify(q_orig, psi_ref, checker, robot_id)
    if q_ref is None:
        # Paper says return null — but we try the other direction
        # as a practical extension before giving up
        return None

    # ── Lines 4-9: random sampling ───────────────────────
    candidates = []   # (|Δψ|, q_new)

    for _ in range(max_samples):
        # Line 6: Δψ ← RandomSample(Δψʳ, 2·Δψʳ)
        delta = np.random.uniform(delta_psi_ref, 2 * delta_psi_ref)

        # Line 7: ψ' ← UpdateArmAngle(ψ, Δψ, u_ψ)
        psi_new = psi_orig + direction * delta

        # Line 8: Verify(p_t, ψ')
        q_new = _verify(q_orig, psi_new, checker, robot_id)
        if q_new is not None:
            # Line 9: Ω.PushBack
            actual_change = abs(compute_arm_angle(q_new) - psi_orig)
            candidates.append((actual_change, q_new))

    if not candidates:
        # Reference passed but no random sample did —
        # fall back to the reference solution
        return q_ref

    # ── Line 10: Ω.Extremum() — largest |Δψ| ────────────
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


# ═════════════════════════════════════════════════════════
#  STEP 5 — PATH UPDATE  (Section 4.2 ¶5)
#
#  "If ψ' is a non-null value, the current target node
#   in the ongoing path can be replaced with the rotated
#   configuration node, instead of replacing the entire
#   path."
# ═════════════════════════════════════════════════════════

def replan_node(path, node_idx, checker, robot_id,
                delta_psi_ref=np.radians(15), max_samples=10,
                detection_scale=1.0):
    """
    Full self-motion pipeline for a single path node.

    Implements Steps 1-5 of Section 4.2:
      1. Check link collisions at the target node
      2. Compute arm angle ψ
      3. Determine rotation direction
      4. Find alternative config (Algorithm 2)
      5. Replace node in path if successful

    Args:
        path            : list of (7,) joint configs
        node_idx        : index of the target node to replan
        checker         : CollisionChecker
        robot_id        : PyBullet robot id
        delta_psi_ref   : Δψʳ (paper: 15°)
        max_samples     : N (paper: 30)
        detection_scale : CBV scale for collision check.
                          Use > 1.0 to match the enlarged detection
                          boundary from the trigger.

    Returns:
        new path (list) if node was replaced,
        original path (same object) if nothing changed
    """
    if node_idx < 1 or node_idx >= len(path) - 1:
        return path   # don't modify start or goal

    q_orig = np.array(path[node_idx], dtype=float)

    # ── Step 1: collision detection (using same scale as trigger) ─
    hits, obs_pos = check_link_collisions(q_orig, checker,
                                           scale=detection_scale)
    if not hits:
        return path   # node is clear even at enlarged scale

    print(f"\n  [selfmotion] Node {node_idx}: links {hits} collide")

    # ── Step 2: arm angle ────────────────────────────────
    psi = compute_arm_angle(q_orig)
    print(f"  [selfmotion] ψ = {np.degrees(psi):.1f}°")

    # ── Step 3: rotation direction ───────────────────────
    if obs_pos is not None:
        direction = determine_rotation_direction(q_orig, obs_pos)
    else:
        direction = +1.0
    print(f"  [selfmotion] direction = {'+'if direction > 0 else '-'}")

    # ── Step 4: Algorithm 2 — try primary direction ──────
    q_new = find_alternative_config(
        q_orig, direction, checker, robot_id,
        delta_psi_ref, max_samples)

    # If primary direction failed, try the opposite
    if q_new is None:
        print(f"  [selfmotion] Primary direction failed, trying opposite")
        q_new = find_alternative_config(
            q_orig, -direction, checker, robot_id,
            delta_psi_ref, max_samples)

    if q_new is None:
        print(f"  [selfmotion] FAILED: no feasible alternative")
        return path

    # ── Guards before accepting ──────────────────────────
    psi_new = compute_arm_angle(q_new)
    psi_change = abs(np.degrees(
        ((psi_new - psi) + np.pi) % (2 * np.pi) - np.pi))

    # Guard 1: arm angle must actually change meaningfully
    MIN_PSI_CHANGE_DEG = 5.0
    if psi_change < MIN_PSI_CHANGE_DEG:
        print(f"  [selfmotion] ψ only changed {psi_change:.1f}° "
              f"(< {MIN_PSI_CHANGE_DEG}°) — rejecting")
        return path

    # ── Step 5: path update ──────────────────────────────
    print(f"  [selfmotion] Replaced node {node_idx}: "
          f"ψ {np.degrees(psi):.1f}° → {np.degrees(psi_new):.1f}° "
          f"(Δ={psi_change:.1f}°)")

    new_path = [np.array(wp, dtype=float) for wp in path]
    new_path[node_idx] = q_new
    return new_path
