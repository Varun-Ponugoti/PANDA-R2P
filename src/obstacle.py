"""
obstacle.py
-----------
Functions for spawning collision obstacles in the
PyBullet simulation. Supports spheres, boxes, and cylinders.

Each obstacle is a static body (mass=0) with both a
collision shape (used by getClosestPoints) and a visual
shape (rendered in the GUI).
"""

import pybullet as p


def add_obstacle(shape: str, position, size,
                 rgba=None) -> int:
    """
    Spawn a static collision obstacle in the simulation.

    Args:
        shape    : 'sphere', 'box', or 'cylinder'
        position : [x, y, z]  world position of the obstacle centre
        size     : float         — radius,           for sphere
                   [lx, ly, lz] — full dimensions,   for box
                   [radius, height] — for cylinder
        rgba     : [r, g, b, a]  colour, default light grey opaque

    Returns:
        PyBullet body id (int).
    """
    if rgba is None:
        rgba = [0.7, 0.7, 0.7, 1.0]

    if shape == 'sphere':
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=size)
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=size,
                                  rgbaColor=rgba)

    elif shape == 'box':
        half = [s / 2 for s in size]
        col  = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis  = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                   rgbaColor=rgba)

    elif shape == 'cylinder':
        radius, height = size
        col = p.createCollisionShape(p.GEOM_CYLINDER,
                                     radius=radius,
                                     height=height)
        vis = p.createVisualShape(p.GEOM_CYLINDER,
                                  radius=radius,
                                  length=height,
                                  rgbaColor=rgba)

    else:
        raise ValueError(f"Unknown obstacle shape '{shape}'. "
                         f"Use 'sphere', 'box', or 'cylinder'.")

    body = p.createMultiBody(
        baseMass                = 0,
        baseCollisionShapeIndex = col,
        baseVisualShapeIndex    = vis,
        basePosition            = position
    )
    return body


def spawn_open_box(position, inner_w, inner_d, inner_h,
                   wall_t=0.01, rgba=None):
    """
    Spawn an open-top box made of 5 thin wall panels:
    one floor and four walls. No lid — objects can be
    dropped in from above.

    Each panel is a separate static PyBullet body so the
    interior is physically hollow and accessible.

    Args:
        position : [x, y, z]  world position of the box CENTRE
                              (centre of the floor panel)
        inner_w  : float  inner width  (x dimension, metres)
        inner_d  : float  inner depth  (y dimension, metres)
        inner_h  : float  inner height (z dimension, metres)
        wall_t   : float  wall thickness (metres), default 0.01
        rgba     : [r, g, b, a]  colour, default dark green opaque

    Returns:
        panel_ids : list of 5 PyBullet body ids
                    [floor, front_wall, back_wall, left_wall, right_wall]

    Z layout (everything relative to position[2]):
        floor panel centre  : z = position[2]
        wall panel centres  : z = position[2] + wall_t/2 + inner_h/2
    """
    if rgba is None:
        rgba = [0.15, 0.40, 0.15, 1.0]   # dark green

    cx, cy, cz = position
    # Half-dimensions for convenience
    hw = inner_w / 2   # half inner width  (x)
    hd = inner_d / 2   # half inner depth  (y)
    ht = wall_t  / 2   # half wall thickness

    panel_ids = []

    def _make_panel(half_extents, centre):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        vis = p.createVisualShape(p.GEOM_BOX,
                                  halfExtents=half_extents,
                                  rgbaColor=rgba)
        body = p.createMultiBody(
            baseMass                = 0,
            baseCollisionShapeIndex = col,
            baseVisualShapeIndex    = vis,
            basePosition            = centre
        )
        panel_ids.append(body)

    # ── Floor ─────────────────────────────────────────────────────────────
    # Full inner footprint, thin slab sitting at cz
    _make_panel(
        half_extents = [hw + wall_t, hd + wall_t, ht],
        centre       = [cx, cy, cz]
    )

    # Wall centres sit one wall-thickness above the floor top face,
    # then rise to half the inner height above that.
    wall_z = cz + wall_t + inner_h / 2

    # ── Front wall  (+x face) ─────────────────────────────────────────────
    _make_panel(
        half_extents = [ht, hd + wall_t, inner_h / 2],
        centre       = [cx + hw + ht, cy, wall_z]
    )

    # ── Back wall   (-x face) ─────────────────────────────────────────────
    _make_panel(
        half_extents = [ht, hd + wall_t, inner_h / 2],
        centre       = [cx - hw - ht, cy, wall_z]
    )

    # ── Left wall   (+y face) ─────────────────────────────────────────────
    _make_panel(
        half_extents = [hw, ht, inner_h / 2],
        centre       = [cx, cy + hd + ht, wall_z]
    )

    # ── Right wall  (-y face) ─────────────────────────────────────────────
    _make_panel(
        half_extents = [hw, ht, inner_h / 2],
        centre       = [cx, cy - hd - ht, wall_z]
    )

    return panel_ids

# ---------------------------------------------------------
#  SCENE BUILDER
# ---------------------------------------------------------

# Table surface z — must match TABLE_SURFACE_Z in simulate.py
TABLE_SURFACE_Z = 0.44

def init_env():
    from boundingvolume import (build_bvol_visuals, update_bvol_visuals,
                                build_obstacle_bvol_visuals)
    S = TABLE_SURFACE_Z

    # ── static table objects ──────────────────────────────────────────────
    BOX_W,    BOX_D,    BOX_H    = 0.10, 0.10, 0.14
    CEREAL_W, CEREAL_D, CEREAL_H = 0.08, 0.06, 0.22
    CUP_R,    CUP_H              = 0.04, 0.12
    BALL_R                       = 0.04
    CAN_R,    CAN_H              = 0.035, 0.115
    BOOK_W,   BOOK_D,   BOOK_H   = 0.20, 0.14, 0.02

    box_pos    = [0.55,  0.25, S + BOX_H    / 2]
    cereal_pos = [0.60, -0.20, S + CEREAL_H / 2]
    cup_pos    = [0.40, -0.28, S + CUP_H    / 2]
    ball_pos   = [0.50,  0.05, S + BALL_R]
    can_pos    = [0.48, -0.18, S + CAN_H    / 2]
    book_pos   = [0.35,  0.30, S + BOOK_H   / 2]

    DBOX_W, DBOX_D, DBOX_H = 0.30, 0.30, 0.18
    DBOX_WALL = 0.015
    dbox_pos  = [-0.10, -0.45, S]

    spawn_open_box(position=dbox_pos, inner_w=DBOX_W, inner_d=DBOX_D,
                   inner_h=DBOX_H, wall_t=DBOX_WALL,
                   rgba=[0.15, 0.40, 0.15, 1.0])

    #── dividing wall — commented out for testing ─────────────────────────
    WALL_L, WALL_T, WALL_H = 0.35, 0.04, 0.45
    wall_pos = [0.50, 0.05, S + WALL_H / 2]
    add_obstacle('box', position=wall_pos,
                 size=[WALL_L, WALL_T, WALL_H], rgba=[0.80, 0.80, 0.75, 1.0])

    # ── robot link bounding volume visuals ───────────────────────────────
    neutral    = [0, 0, 0, -1.5708, 0, 1.5708, 0]
    visual_ids = build_bvol_visuals()
    update_bvol_visuals(visual_ids, neutral, TABLE_SURFACE_Z)

    # ── obstacle bounding volume visuals ─────────────────────────────────
    # Static — placed once at fixed world positions, no per-frame update needed
    build_obstacle_bvol_visuals()

    return visual_ids

def build_scene():
    """
    Spawn all table objects, the open drop box, and the
    floating mid-path obstacles into the PyBullet simulation.

    All object z positions are computed relative to TABLE_SURFACE_Z
    so everything sits correctly on the table surface.

    Returns:
        visual_ids : list of bounding-volume visual body ids
                     (from build_bvol_visuals / update_bvol_visuals)
    """
    from boundingvolume import (build_bvol_visuals, update_bvol_visuals,
                                build_obstacle_bvol_visuals)

    S = TABLE_SURFACE_Z

    # ── static table objects ──────────────────────────────────────────────
    BOX_W,    BOX_D,    BOX_H    = 0.10, 0.10, 0.14
    CEREAL_W, CEREAL_D, CEREAL_H = 0.08, 0.06, 0.22
    CUP_R,    CUP_H              = 0.04, 0.12
    BALL_R                       = 0.04
    CAN_R,    CAN_H              = 0.035, 0.115
    BOOK_W,   BOOK_D,   BOOK_H   = 0.20, 0.14, 0.02

    box_pos    = [0.55,  0.25, S + BOX_H    / 2]
    cereal_pos = [0.60, -0.20, S + CEREAL_H / 2]
    cup_pos    = [0.40, -0.28, S + CUP_H    / 2]
    ball_pos   = [0.50,  0.05, S + BALL_R]
    can_pos    = [0.48, -0.18, S + CAN_H    / 2]
    book_pos   = [0.35,  0.30, S + BOOK_H   / 2]

    DBOX_W, DBOX_D, DBOX_H = 0.30, 0.30, 0.18
    DBOX_WALL = 0.015
    dbox_pos  = [-0.10, -0.45, S]

    spawn_open_box(position=dbox_pos, inner_w=DBOX_W, inner_d=DBOX_D,
                   inner_h=DBOX_H, wall_t=DBOX_WALL,
                   rgba=[0.15, 0.40, 0.15, 1.0])

    add_obstacle('box',      position=box_pos,
                 size=[BOX_W, BOX_D, BOX_H], rgba=[0.72, 0.52, 0.30, 1.0])
    add_obstacle('box',      position=cereal_pos,
                 size=[CEREAL_W, CEREAL_D, CEREAL_H], rgba=[0.85, 0.15, 0.15, 1.0])
    add_obstacle('cylinder', position=cup_pos,
                 size=[CUP_R, CUP_H], rgba=[0.95, 0.95, 0.95, 1.0])
    add_obstacle('sphere',   position=ball_pos,
                 size=BALL_R, rgba=[0.80, 0.90, 0.10, 1.0])
    add_obstacle('cylinder', position=can_pos,
                 size=[CAN_R, CAN_H], rgba=[0.70, 0.70, 0.75, 1.0])
    add_obstacle('box',      position=book_pos,
                 size=[BOOK_W, BOOK_D, BOOK_H], rgba=[0.10, 0.20, 0.60, 1.0])

    #── dividing wall — commented out for testing ─────────────────────────
    WALL_L, WALL_T, WALL_H = 0.35, 0.04, 0.45
    wall_pos = [0.50, 0.05, S + WALL_H / 2]
    add_obstacle('box', position=wall_pos,
                 size=[WALL_L, WALL_T, WALL_H], rgba=[0.80, 0.80, 0.75, 1.0])

    # ── robot link bounding volume visuals ───────────────────────────────
    neutral    = [0, 0, 0, -1.5708, 0, 1.5708, 0]
    visual_ids = build_bvol_visuals()
    update_bvol_visuals(visual_ids, neutral, TABLE_SURFACE_Z)

    # ── obstacle bounding volume visuals ─────────────────────────────────
    # Static — placed once at fixed world positions, no per-frame update needed
    build_obstacle_bvol_visuals()

    return visual_ids
