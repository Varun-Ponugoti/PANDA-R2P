"""
simulate.py
-----------
Entry point for the bidirectional RRT simulation.

Modes:
  --rawpath          Animate along the raw BiRRT path
  --optimizedpath    Animate along the CBS-optimised path

Scene selection:
  --scene NAME       Choose a registered scene (default: "default")
"""

import sys
import time
import argparse
import pybullet as p
import pybullet_data
import numpy as np

sys.path.insert(0, "src")

from config           import PANDA_JOINT_INDICES, SIM_HZ, SEG_DURATION
from boundingvolume   import (set_joint_angles, update_bvol_visuals,
                              build_path_bvol, forward_kinematics,
                              get_bvol_world_transform, LINK_BVOLS)
from collision        import CollisionChecker
from birrt            import (bidirectional_rrt_connect,
                              generate_quintic_trajectory,
                              generate_switch_trajectory)
from plot             import plot_trajectories
from pathoptimize     import optimize_path
from dynamicobstacle  import spawn_dynamic_sphere, SPHERE_BV_RADIUS
from rewire           import rewire, check_path_collision
from selfmotion       import check_link_collisions, replan_node
from scene            import load_scene, list_scenes

_SPAWN_FRAME_RATIO = 0.30

# ---------------------------------------------------------
#  CONSTANTS
# ---------------------------------------------------------

TABLE_W         = 1.40
TABLE_D         = 1.10
TABLE_THICKNESS = 0.04
TABLE_HEIGHT    = 0.40
TABLE_SURFACE_Z = TABLE_HEIGHT + TABLE_THICKNESS   # 0.44

# Section 4.2 Step 1: "diameters of real-time CBVs are set larger
# to ensure timely avoidance."  This scale inflates the link
# bounding volumes for self-motion detection only — planning still
# uses tight (1.0×) volumes.
SELFMOTION_DETECTION_SCALE = 1.3

# After a self-motion trigger, skip this many frames before
# checking again (prevents rapid re-triggering on the same obstacle).
SELFMOTION_COOLDOWN_FRAMES = 120


# ---------------------------------------------------------
#  SETUP
# ---------------------------------------------------------

def setup_pybullet() -> int:
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    table_half   = [TABLE_W / 2, TABLE_D / 2,
                    (TABLE_HEIGHT + TABLE_THICKNESS) / 2]
    table_centre = [0.4, 0.0, (TABLE_HEIGHT + TABLE_THICKNESS) / 2]

    table_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=table_half)
    table_vis = p.createVisualShape(
        p.GEOM_BOX, halfExtents=table_half,
        rgbaColor=[0.55, 0.35, 0.15, 1.0])
    p.createMultiBody(baseMass=0,
                      baseCollisionShapeIndex=table_col,
                      baseVisualShapeIndex=table_vis,
                      basePosition=table_centre)

    robot = p.loadURDF(
        "franka_panda/panda.urdf",
        basePosition=[0.0, 0.0, TABLE_SURFACE_Z],
        useFixedBase=True)

    neutral = [0, 0, 0, -1.5708, 0, 1.5708, 0]
    set_joint_angles(robot, neutral)
    p.stepSimulation()
    return robot


# ---------------------------------------------------------
#  SELFMOTION OBSTACLE PLACEMENT
# ---------------------------------------------------------

def _place_selfmotion_obstacle(sm_config, path_opt, start, checker):
    """
    Place a test sphere obstacle for the selfmotion scene.
    Uses the forearm midpoint at the target waypoint, offset
    radially from the S-W axis so self-motion can clear it.

    Only spawns the visual + registers with the checker.
    No selfmotion logic here.
    """
    base_off = np.array([0.0, 0.0, TABLE_SURFACE_Z])
    sphere_radius = sm_config.radius
    rgba = sm_config.rgba

    # Interpolate along the path at the desired ratio.
    # With a 2-node path, indexing gives the same node regardless
    # of ratio. Instead, linearly interpolate in joint space.
    ratio = sm_config.waypoint_ratio
    n = len(path_opt)
    if n <= 2:
        q_a = np.array(path_opt[0], dtype=float)
        q_b = np.array(path_opt[-1], dtype=float)
        q_mid = q_a + ratio * (q_b - q_a)
    else:
        # Map ratio to a fractional index and interpolate
        frac_idx = ratio * (n - 1)
        lo = int(frac_idx)
        hi = min(lo + 1, n - 1)
        t = frac_idx - lo
        q_mid = (1 - t) * np.array(path_opt[lo]) + t * np.array(path_opt[hi])

    # FK at mid-path: get Shoulder, Elbow, Wrist positions
    transforms = forward_kinematics(q_mid)
    S = transforms[0][:3, 3] + base_off
    E = transforms[3][:3, 3] + base_off
    W = transforms[5][:3, 3] + base_off

    # S-W axis
    sw = W - S
    sw_len = np.linalg.norm(sw)
    sw_hat = sw / sw_len if sw_len > 1e-6 else np.array([0, 0, 1.0])

    # Forearm midpoint (between elbow and wrist)
    forearm_mid = (E + W) * 0.5

    # Radial direction: from S-W axis toward the forearm midpoint
    sf = forearm_mid - S
    along_axis = np.dot(sf, sw_hat) * sw_hat
    radial = sf - along_axis
    arm_radius = np.linalg.norm(radial)
    radial_hat = radial / arm_radius if arm_radius > 1e-6 else np.array([0, 1, 0.0])

    # Place sphere just past the forearm's radial position
    axis_point = S + along_axis
    sphere_pos = axis_point + radial_hat * (arm_radius + sphere_radius * 0.3)

    print(f"\n  Self-motion obstacle placement:")
    print(f"    arm_radius from S-W axis: {arm_radius*1000:.0f}mm")
    print(f"    sphere at: [{sphere_pos[0]:.3f}, {sphere_pos[1]:.3f}, "
          f"{sphere_pos[2]:.3f}]")

    # Spawn visual sphere
    vis = p.createVisualShape(
        p.GEOM_SPHERE, radius=sphere_radius, rgbaColor=rgba)
    col_shape = p.createCollisionShape(
        p.GEOM_SPHERE, radius=sphere_radius)
    p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=col_shape,
        baseVisualShapeIndex=vis,
        basePosition=sphere_pos.tolist())

    # BV visual (slightly larger, transparent)
    bv_r = sphere_radius * 1.1
    bv_vis = p.createVisualShape(
        p.GEOM_SPHERE, radius=bv_r,
        rgbaColor=[1.0, 0.5, 0.0, 0.3])
    p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=-1,
        baseVisualShapeIndex=bv_vis,
        basePosition=sphere_pos.tolist())

    # Register with collision checker
    checker.add_obstacle({
        'name':     sm_config.label,
        'shape':    'sphere',
        'params':   (sphere_radius,),
        'position': sphere_pos.tolist(),
    })
    print(f"    Registered with collision checker.")
    return sphere_pos


# ---------------------------------------------------------
#  PLAY TRAJECTORY
# ---------------------------------------------------------

def _play_trajectory(robot, positions, velocities, accelerations,
                     visual_ids,
                     dt, dyn_sphere, checker, samples, q_samples,
                     path_opt, spawn_ee=None, dyn_config=None,
                     sm_cooldown_until=0):
    """
    Play a pre-computed trajectory.

    Returns:
        ('done',       dyn_sphere, sm_cooldown)
        ('rewire',     k, new_path, dyn_sphere, sm_cooldown, Qc, Vc, Ac)
        ('selfmotion', k, new_path, dyn_sphere, sm_cooldown, Qc, Vc, Ac)

    Qc/Vc/Ac are the commanded state at the trigger frame for Eq. 14.
    """
    total = len(positions)
    dyn_spawn_frame = int(total * (dyn_config.spawn_ratio
                                   if dyn_config else _SPAWN_FRAME_RATIO))

    for k in range(total):
        q   = positions[k]
        qd  = velocities[k]
        qdd = accelerations[k]

        # On Mac, PyBullet rendering through Metal is slow.
        render_every = max(1, int(1.0 / (60 * dt)))  # ~60fps visual
        if k % render_every == 0:
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
        else:
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)

        for idx, joint in enumerate(PANDA_JOINT_INDICES):
            p.setJointMotorControl2(
                bodyIndex=robot, jointIndex=joint,
                controlMode=p.POSITION_CONTROL,
                targetPosition=q[idx], targetVelocity=qd[idx],
                positionGain=0.5, velocityGain=1.0, force=200)
        p.stepSimulation()

        q_actual = np.array([
            p.getJointState(robot, j)[0]
            for j in PANDA_JOINT_INDICES])

        if visual_ids is not None:
            update_bvol_visuals(visual_ids, q_actual, TABLE_SURFACE_Z)

        # ── Dynamic sphere (EE-level, Section 4.1) ───────────
        if dyn_sphere is None and dyn_config is not None \
           and spawn_ee is not None and k == dyn_spawn_frame:
            dyn_sphere = spawn_dynamic_sphere(spawn_ee)
            spawn_ee = None

        if dyn_sphere is not None:
            dyn_sphere.step()
            if dyn_sphere.has_stopped() and \
               not getattr(dyn_sphere, '_registered', False):
                checker.add_obstacle(dyn_sphere.get_obstacle_dict())
                dyn_sphere._registered = True

            if dyn_sphere.has_stopped() and \
               getattr(dyn_sphere, '_registered', False):
                if not getattr(dyn_sphere, '_rewired', False):
                    coll = check_path_collision(
                        samples, dyn_sphere.position, SPHERE_BV_RADIUS)
                    if coll:
                        rewired = rewire(
                            path_opt, samples, q_samples,
                            dyn_sphere.position, SPHERE_BV_RADIUS, checker)
                        dyn_sphere._rewired = True
                        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
                        return ('rewire', k, rewired,
                                dyn_sphere, sm_cooldown_until,
                                q, qd, qdd)

        # ── Self-motion detection (Section 4.2 Step 1) ───────
        #    Only trigger for links 0-4 (shoulder → forearm) which
        #    actually move during arm-angle rotation.  Links 5-7
        #    (wrist/hand) are near the fixed EE and can't be helped
        #    by self-motion — they need path rewiring instead.
        SELFMOTION_LINKS = {0, 1, 2, 3, 4}

        if checker is not None and k >= sm_cooldown_until:
            hits, obs_pos = check_link_collisions(
                q_actual, checker, scale=SELFMOTION_DETECTION_SCALE)

            # Filter to only links self-motion can help
            sm_hits = [h for h in hits if h in SELFMOTION_LINKS]

            if sm_hits:
                print(f"\n  [detect] Enlarged CBV hit at frame "
                      f"{k}/{total}: links {sm_hits}"
                      f"{' (skipped: '+str([h for h in hits if h not in SELFMOTION_LINKS])+')' if len(hits) > len(sm_hits) else ''}")

                # Map frame → target node (the node we're heading toward)
                n_segs = max(1, len(path_opt) - 1)
                fps = max(1, total // n_segs)
                target_idx = min(k // fps + 1, len(path_opt) - 1)
                # Clamp to interior nodes (don't modify start or goal)
                target_idx = max(1, min(target_idx, len(path_opt) - 2))

                print(f"  [detect] Target node: {target_idx}/{len(path_opt)-1}")

                new_path = replan_node(
                    path_opt, target_idx, checker, robot,
                    delta_psi_ref=np.radians(45),
                    max_samples=10,
                    detection_scale=SELFMOTION_DETECTION_SCALE)

                if new_path is not path_opt:
                    # Self-motion succeeded — short cooldown
                    sm_cooldown_until = k + SELFMOTION_COOLDOWN_FRAMES
                    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
                    return ('selfmotion', k, new_path,
                            dyn_sphere, sm_cooldown_until,
                            q, qd, qdd, target_idx)
                else:
                    # Failed — moderate cooldown, but keep checking
                    sm_cooldown_until = k + SELFMOTION_COOLDOWN_FRAMES

        # Render at ~60fps display rate, not every sim step
        if k % max(1, int(1.0 / (60 * dt))) == 0:
            time.sleep(1.0 / 60)
        if k % 50 == 0 or k == total - 1:
            print(f"\r  Frame {k+1}/{total}", end="", flush=True)

    print()
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    return ('done', dyn_sphere, sm_cooldown_until)


# ---------------------------------------------------------
#  PRE-FLIGHT PATH SCAN
# ---------------------------------------------------------

def _scan_and_fix_path(path, checker, robot):
    """
    Fix all colliding nodes in one pass before playing.
    Also checks midpoints between consecutive nodes.
    """
    from selfmotion import (check_link_collisions, compute_arm_angle,
                            find_alternative_config,
                            determine_rotation_direction)

    fixed = [np.array(wp, dtype=float) for wp in path]
    n = len(fixed)
    n_fixed = 0

    for i in range(1, n - 1):
        node_hits, obs_pos = check_link_collisions(
            fixed[i], checker, scale=SELFMOTION_DETECTION_SCALE)
        q_mid = 0.5 * (fixed[i - 1] + fixed[i])
        mid_hits, mid_obs = check_link_collisions(
            q_mid, checker, scale=SELFMOTION_DETECTION_SCALE)

        if not node_hits and not mid_hits:
            continue

        obs = obs_pos if obs_pos is not None else mid_obs
        direction = determine_rotation_direction(fixed[i], obs) \
                    if obs is not None else +1.0

        q_new = find_alternative_config(
            fixed[i], direction, checker, robot,
            delta_psi_ref=np.radians(45), max_samples=10)
        if q_new is None:
            q_new = find_alternative_config(
                fixed[i], -direction, checker, robot,
                delta_psi_ref=np.radians(45), max_samples=10)

        if q_new is not None:
            psi_change = abs(np.degrees(
                ((compute_arm_angle(q_new) - compute_arm_angle(fixed[i]))
                 + np.pi) % (2 * np.pi) - np.pi))
            if psi_change >= 5.0:
                psi_o = np.degrees(compute_arm_angle(fixed[i]))
                psi_n = np.degrees(compute_arm_angle(q_new))
                print(f"  [scan] Node {i}/{n-1}: "
                      f"ψ {psi_o:.1f}° → {psi_n:.1f}° (Δ={psi_change:.1f}°)")
                fixed[i] = q_new
                n_fixed += 1
            else:
                print(f"  [scan] Node {i}/{n-1}: Δψ={psi_change:.1f}° too small")
        else:
            print(f"  [scan] Node {i}/{n-1}: no alternative found")

    if n_fixed > 0:
        print(f"  [scan] Fixed {n_fixed} node(s)")
    return fixed


# ---------------------------------------------------------
#  ANIMATE PATH
# ---------------------------------------------------------

def animate_path(robot, path, visual_ids=None,
                 seg_duration=SEG_DURATION, hz=SIM_HZ,
                 loop=True, spawn_ee=None, checker=None,
                 samples=None, q_samples=None,
                 dyn_config=None):
    """Animate path with pre-flight scan + Eq. 14 trajectory switching."""
    current_path = path
    dyn_sphere   = None
    sm_cooldown  = 0
    dt = 1.0 / hz
    p.setTimeStep(dt)

    switch_state = None

    print("Animating — press Ctrl-C to stop.")
    try:
        while True:
            # Pre-flight: fix all colliding nodes at once
            current_path = _scan_and_fix_path(
                current_path, checker, robot)

            # Generate trajectory
            if switch_state is not None:
                Qc, Vc, Ac, remaining = switch_state
                switch_state = None
                print(f"  [OTG] Eq. 14 switch: Tr=0.5s, "
                      f"{len(remaining)} remaining waypoints")
                positions, velocities, accels = generate_switch_trajectory(
                    Qc, Vc, Ac, remaining,
                    reaction_time=0.5,
                    seg_duration=seg_duration, hz=hz)
            else:
                positions, velocities, accels = generate_quintic_trajectory(
                    current_path, seg_duration, hz)

            total = len(positions)
            print(f"Trajectory: {total} frames, "
                  f"{len(current_path)-1} segments.")

            result = _play_trajectory(
                robot, positions, velocities, accels, visual_ids,
                dt, dyn_sphere, checker, samples, q_samples,
                current_path, spawn_ee=spawn_ee,
                dyn_config=dyn_config,
                sm_cooldown_until=sm_cooldown)

            if result[0] == 'done':
                _, dyn_sphere, sm_cooldown = result
                if loop:
                    time.sleep(0.5)
                    continue
                else:
                    break

            # Unpack event with commanded state (Eq. 14)
            if result[0] == 'selfmotion':
                (event_type, frame_k, new_path,
                 dyn_sphere, sm_cooldown,
                 Qc, Vc, Ac, target_idx) = result
            else:
                (event_type, frame_k, new_path,
                 dyn_sphere, sm_cooldown,
                 Qc, Vc, Ac) = result
                target_idx = None

            print(f"  [{event_type}] Switching trajectory (Eq. 14)...")

            # For selfmotion: start from the modified target node forward.
            # For rewire: find closest waypoint.
            if target_idx is not None:
                remaining = new_path[target_idx:]
            else:
                best_idx = int(np.argmin([
                    np.linalg.norm(np.array(wq) - np.array(Qc))
                    for wq in new_path]))
                remaining = new_path[best_idx:]

            if len(remaining) < 2:
                remaining = new_path[-2:]

            # Re-densify if the remaining path is too short.
            # Without this, a 2-node path [fixed_node, goal] has one
            # segment that interpolates the arm angle straight back
            # through the obstacle.
            MIN_REMAINING = 5
            if len(remaining) < MIN_REMAINING and len(remaining) >= 2:
                dense = []
                n_segs = len(remaining) - 1
                splits = max(1, (MIN_REMAINING - len(remaining) + n_segs - 1) // n_segs)
                for i in range(n_segs):
                    qa = np.array(remaining[i], dtype=float)
                    qb = np.array(remaining[i + 1], dtype=float)
                    dense.append(qa)
                    for j in range(1, splits + 1):
                        dense.append(qa + (j / (splits + 1)) * (qb - qa))
                dense.append(np.array(remaining[-1], dtype=float))
                remaining = dense

            # Store switch state for next iteration
            switch_state = (
                np.array(Qc), np.array(Vc), np.array(Ac),
                remaining)
            current_path = remaining

            # Draw updated path (rendering OFF to prevent visual snap)
            color = [1.0, 0.0, 1.0] if event_type == 'rewire' \
                    else [0.2, 0.4, 1.0]
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
            for i in range(len(new_path) - 1):
                set_joint_angles(robot, new_path[i])
                p.performCollisionDetection()
                ea = list(p.getLinkState(robot, 11)[4])
                set_joint_angles(robot, new_path[i + 1])
                p.performCollisionDetection()
                eb = list(p.getLinkState(robot, 11)[4])
                p.addUserDebugLine(ea, eb,
                                   lineColorRGB=color,
                                   lineWidth=2.5, lifeTime=0)

            # Restore robot to commanded position, then re-enable rendering
            set_joint_angles(robot, Qc)
            if visual_ids is not None:
                update_bvol_visuals(visual_ids, np.array(Qc),
                                    TABLE_SURFACE_Z)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
            spawn_ee = None
            # Brief cooldown to get past the immediate Qc position,
            # but short enough to catch the next collision
            sm_cooldown = 30

    except KeyboardInterrupt:
        print("\nAnimation stopped.")


# ---------------------------------------------------------
#  VISUALISATION HELPERS
# ---------------------------------------------------------

def get_end_effector_pos(robot, q):
    current = [p.getJointState(robot, j)[0] for j in PANDA_JOINT_INDICES]
    set_joint_angles(robot, q)
    p.performCollisionDetection()
    pos = list(p.getLinkState(robot, 11)[4])
    set_joint_angles(robot, current)
    return pos


def draw_path_visuals(robot, path, line_color=None, draw_markers=False):
    if line_color is None:
        line_color = [1.0, 0.9, 0.0]
    ee = [get_end_effector_pos(robot, q) for q in path]
    for i in range(len(ee) - 1):
        p.addUserDebugLine(ee[i], ee[i+1],
                           lineColorRGB=line_color,
                           lineWidth=2.0, lifeTime=0)
    if draw_markers:
        for pos, rgba, label, tcol in [
            (ee[0],  [0, 1, 0, 1], "START", [0, 0.8, 0]),
            (ee[-1], [1, 0, 0, 1], "GOAL",  [0.9, 0.1, 0.1]),
        ]:
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.03,
                                      rgbaColor=rgba)
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1,
                              baseVisualShapeIndex=vis, basePosition=pos)
            p.addUserDebugText(label,
                               [pos[0], pos[1], pos[2] + 0.06],
                               textColorRGB=tcol, textSize=1.4,
                               lifeTime=0)
    print(f"  {len(ee)} waypoints, colour={line_color}.")


# ---------------------------------------------------------
#  MAIN
# ---------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Franka BiRRT simulation")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--rawpath', action='store_true')
    g.add_argument('--optimizedpath', action='store_true')
    ap.add_argument('--scene', type=str, default='default',
                    help=f'Scene: {", ".join(list_scenes())}')
    return ap.parse_args()


def main():
    args = parse_args()

    # ── Scene ─────────────────────────────────────────────
    print(f"Loading scene: {args.scene}")
    robot = setup_pybullet()
    print(f"Robot body id: {robot}")

    builder = load_scene(args.scene)
    builder.spawn_all()
    visual_ids = builder.build_visuals()
    bvols = builder.get_obstacle_bvols()

    # ── Start / goal configs ──────────────────────────────
    _book_target = [0.35, 0.30, TABLE_SURFACE_Z + 0.21]
    _ee_down = [1.0, 0.0, 0.0, 0.0]
    _ll = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
    _ul = [ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973]
    _jr = [hi - lo for hi, lo in zip(_ul, _ll)]
    _rp = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]

    set_joint_angles(robot, _rp)
    p.performCollisionDetection()

    _ik = p.calculateInverseKinematics(
        robot, 11, _book_target, _ee_down,
        lowerLimits=_ll, upperLimits=_ul,
        jointRanges=_jr, restPoses=_rp,
        maxNumIterations=500, residualThreshold=1e-5)
    start = np.clip(np.array(_ik[:7]), _ll, _ul)
    goal = np.array([-0.658, -0.349, -1.115, -2.445, -0.404, 2.245, -0.703])

    print(f"Start: {[round(v, 3) for v in start]}")
    print(f"Goal:  {[round(v, 3) for v in goal]}")

    set_joint_angles(robot, start)
    p.performCollisionDetection()
    ee_pos = p.getLinkState(robot, 11)[4]
    ee_err = np.linalg.norm(np.array(ee_pos) - np.array(_book_target))
    print(f"IK EE error: {ee_err*1000:.1f} mm")
    if ee_err > 0.05:
        print("WARNING: IK solution may be poor — EE error > 50mm")

    update_bvol_visuals(visual_ids, start, TABLE_SURFACE_Z)
    p.stepSimulation()
    time.sleep(0.5)

    # ── Collision checker ─────────────────────────────────
    checker = CollisionChecker(obstacles=bvols)

    # ── BiRRT ─────────────────────────────────────────────
    print("\n" + "-" * 50)
    print("  BiRRT planning")
    print("-" * 50)
    path_raw = bidirectional_rrt_connect(start, goal, checker)
    if path_raw is None:
        print("BiRRT failed.")
        p.disconnect()
        return
    print(f"Raw path: {len(path_raw)} waypoints")

    # ── Optimise ──────────────────────────────────────────
    print("\n" + "-" * 50)
    print("  Path optimisation")
    print("-" * 50)
    path_opt = optimize_path(path_raw, checker)
    print(f"Optimised: {len(path_opt)} waypoints")

    # ── Draw paths ────────────────────────────────────────
    draw_path_visuals(robot, path_raw, line_color=[1.0, 0.5, 0.0])
    draw_path_visuals(robot, path_opt,
                      line_color=[0.0, 0.9, 0.9], draw_markers=True)

    ee_opt = [get_end_effector_pos(robot, q) for q in path_opt]
    _, ee_sampled, q_sampled = build_path_bvol(ee_opt, path_opt)

    # ── Dynamic obstacle config ───────────────────────────
    dyn_config = None
    if builder.has_dynamic_obstacles():
        dyn_config = builder.get_dynamic_obstacles()[0]
        print(f"Dynamic obstacle: spawn at {dyn_config.spawn_ratio:.0%}")

    # ── Self-motion test obstacle (placement only) ────────
    if builder.has_selfmotion_tests():
        sm_config = builder.get_selfmotion_tests()[0]
        _place_selfmotion_obstacle(sm_config, path_opt, start, checker)
        set_joint_angles(robot, start)
        update_bvol_visuals(visual_ids, start, TABLE_SURFACE_Z)
        p.stepSimulation()

    # ── Animate ───────────────────────────────────────────
    print("\n" + "-" * 50)
    if args.rawpath:
        print("  Animating raw path")
        anim_path = path_raw
    else:
        print("  Animating optimised path")
        anim_path = path_opt

    # Ensure enough interior nodes for self-motion.
    # With only 2 nodes (start, goal) there's nothing to modify.
    # Insert interpolated midpoints so the arm has nodes to replan.
    # Ensure enough interior nodes for self-motion.
    # With too few nodes, the transition from a fixed node back to
    # the goal happens in one large segment that crosses through
    # the obstacle.  More nodes = more gradual return to goal angle.
    MIN_NODES = 10
    if len(anim_path) < MIN_NODES:
        n_segs = len(anim_path) - 1
        splits = max(1, (MIN_NODES - len(anim_path) + n_segs - 1) // n_segs)
        dense = []
        for i in range(n_segs):
            qa = np.array(anim_path[i], dtype=float)
            qb = np.array(anim_path[i + 1], dtype=float)
            dense.append(qa)
            for j in range(1, splits + 1):
                dense.append(qa + (j / (splits + 1)) * (qb - qa))
        dense.append(np.array(anim_path[-1], dtype=float))
        print(f"  Densified: {len(anim_path)} → {len(dense)} waypoints")
        anim_path = dense

    print("-" * 50)

    animate_path(robot, anim_path, visual_ids=visual_ids, loop=False,
                 spawn_ee=ee_sampled, checker=checker,
                 samples=ee_sampled, q_samples=q_sampled,
                 dyn_config=dyn_config)

    total_time = (len(anim_path) - 1) * SEG_DURATION
    print(f"\nTotal time: {total_time:.2f}s")

    print("\nPress Ctrl-C to plot and exit.")
    try:
        while True:
            p.stepSimulation()
            time.sleep(1.0 / 60)
    except KeyboardInterrupt:
        pass
    p.disconnect()

    print("\nGenerating plots...")
    t_r, p_r, v_r, a_r = _compute_trajectory(path_raw, SEG_DURATION, SIM_HZ)
    t_o, p_o, v_o, a_o = _compute_trajectory(path_opt, SEG_DURATION, SIM_HZ)
    plot_trajectories(t_r, p_r, v_r, a_r, t_o, p_o, v_o, a_o)


def _compute_trajectory(path, seg_duration, hz):
    positions, velocities, accelerations = generate_quintic_trajectory(
        path, seg_duration, hz)
    dt = 1.0 / hz
    t = [i * dt for i in range(len(positions))]
    return np.array(t), np.array(positions), \
           np.array(velocities), np.array(accelerations)


if __name__ == "__main__":
    main()
