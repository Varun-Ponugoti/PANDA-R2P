"""
dynamicobstacle.py
------------------
A single dynamic sphere that rolls toward the robot's planned
end-effector path, then stops at a random waypoint somewhere
between the midpoint and near-goal of that path.

Flow
----
1. After BiRRT planning, call spawn_dynamic_sphere() to create
   the PyBullet body and get back a DynamicSphere object.

2. Call sphere.choose_stop_waypoint(ee_positions) to pick a
   random stop point on the EE path (between 50% and 90% along).

3. During animation, call sphere.step() each frame.  The sphere
   slides toward its stop position at a fixed speed, then halts.
   Once halted, sphere.has_stopped() returns True.

4. The collision checker is updated via sphere.get_obstacle_dict()
   which returns the sphere's current position for FCL.

The sphere starts from outside the workspace (far side, same
height as the path midpoint) and travels in a straight line
to the stop point.
"""

import numpy as np
import pybullet as p
import time


# Sphere physical properties
SPHERE_RADIUS   = 0.055          # metres  (di = 1.1 * 0.05)
SPHERE_RGBA     = [0.9, 0.2, 0.1, 1.0]   # bright red
SPHERE_SPEED    = 0.06          # metres per simulation step

# Bounding volume: same radius scaled by 1.1
SPHERE_BV_RADIUS = round(1.1 * SPHERE_RADIUS, 4)   # 0.0605 m
SPHERE_BV_RGBA   = [1.0, 0.2, 0.2, 0.30]           # red semi-transparent


class DynamicSphere:
    """
    A sphere that moves toward a stop point on the EE path
    and halts there, becoming a static obstacle.

    Attributes:
        body_id    : PyBullet body id
        position   : current [x, y, z] world position (numpy array)
        stop_pos   : [x, y, z] target stop position
        _stopped   : True once the sphere has reached stop_pos
    """

    def __init__(self, body_id: int, bv_body_id: int, start_pos: np.ndarray):
        self.body_id    = body_id
        self.bv_body_id = bv_body_id   # visual-only BV body
        self.position   = start_pos.copy()
        self.stop_pos   = None
        self._stopped   = False

    def choose_stop_waypoint(self, ee_positions: list):
        """
        Pick a random stop point on the EE path between
        50% and 90% along the path (midway to near-goal).

        Args:
            ee_positions : list of [x,y,z] end-effector positions
                           corresponding to the planned path waypoints
        """
        n = len(ee_positions)
        # Sample index between 50% and 90% of the path.
        # Fall back gracefully if the path is very short.
        lo = int(0.50 * n)
        hi = int(0.90 * n)
        if lo >= hi:
            idx = max(0, n // 2)
        else:
            idx = np.random.randint(lo, hi)
        self.stop_pos = np.array(ee_positions[idx], dtype=float)
        print(f"Dynamic sphere stop waypoint: index {idx}/{n}  "
              f"pos=[{self.stop_pos[0]:.3f}, "
              f"{self.stop_pos[1]:.3f}, "
              f"{self.stop_pos[2]:.3f}]")

    def step(self):
        """
        Advance the sphere one simulation step toward stop_pos.
        Does nothing once the sphere has stopped.
        """
        if self._stopped or self.stop_pos is None:
            return

        delta = self.stop_pos - self.position
        dist  = np.linalg.norm(delta)

        if dist <= SPHERE_SPEED:
            self.position  = self.stop_pos.copy()
            self._stopped  = True
        else:
            self.position += SPHERE_SPEED * (delta / dist)

        orient = [0, 0, 0, 1]
        p.resetBasePositionAndOrientation(
            self.body_id, self.position.tolist(), orient)
        p.resetBasePositionAndOrientation(
            self.bv_body_id, self.position.tolist(), orient)

    def has_stopped(self) -> bool:
        return self._stopped

    def get_obstacle_dict(self) -> dict:
        """
        Return an obstacle dict compatible with CollisionChecker
        so the sphere can be added to collision detection once stopped.
        """
        return {
            'name'    : 'dynamic_sphere',
            'shape'   : 'sphere',
            'params'  : (SPHERE_RADIUS,),
            'position': self.position.tolist(),
        }


def spawn_dynamic_sphere(ee_positions: list) -> DynamicSphere:
    """
    Create the PyBullet sphere body and return a DynamicSphere instance.

    The sphere starts from a position outside the workspace —
    offset along +x from the path midpoint at the same height —
    so it visibly rolls in from the side.

    Args:
        ee_positions : list of [x,y,z] EE positions along the path

    Returns:
        DynamicSphere instance (stop waypoint not yet chosen)
    """
    # Start position: outside the workspace, same height as path midpoint
    mid      = np.array(ee_positions[len(ee_positions) // 2], dtype=float)
    start    = np.array([mid[0] + 0.80, mid[1], mid[2]], dtype=float)

    col = p.createCollisionShape(p.GEOM_SPHERE, radius=SPHERE_RADIUS)
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=SPHERE_RADIUS,
                              rgbaColor=SPHERE_RGBA)
    body_id = p.createMultiBody(
        baseMass                = 0,
        baseCollisionShapeIndex = col,
        baseVisualShapeIndex    = vis,
        basePosition            = start.tolist()
    )

    # Bounding volume — visual only, no collision shape
    bv_vis = p.createVisualShape(p.GEOM_SPHERE, radius=SPHERE_BV_RADIUS,
                                 rgbaColor=SPHERE_BV_RGBA)
    bv_body_id = p.createMultiBody(
        baseMass                = 0,
        baseCollisionShapeIndex = -1,
        baseVisualShapeIndex    = bv_vis,
        basePosition            = start.tolist()
    )

    sphere = DynamicSphere(body_id, bv_body_id, start)
    sphere.choose_stop_waypoint(ee_positions)

    print(f"Dynamic sphere spawned at [{start[0]:.3f}, "
          f"{start[1]:.3f}, {start[2]:.3f}]")
    return sphere
