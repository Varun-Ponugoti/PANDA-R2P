"""
scene.py
--------
Modular scene composition for PyBullet simulation.

Single source of truth for every object in a scene — dimensions,
position, colour, bounding-volume scale factor — all live in one
place.  No more keeping build_scene() and OBSTACLE_BVOLS in sync.

Usage:
    from scene import load_scene

    builder = load_scene("default")
    builder.spawn_all()                   # populates PyBullet
    visual_ids = builder.build_visuals()  # robot + obstacle BV visuals
    bvols = builder.get_obstacle_bvols()  # for collision checker

    # Dynamic obstacles (spawn during animation, not at planning time)
    if builder.has_dynamic_obstacles():
        for cfg in builder.get_dynamic_obstacles():
            # pass cfg to your animation loop to spawn mid-execution
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

from obstacle import add_obstacle, spawn_open_box
from boundingvolume import (build_bvol_visuals, update_bvol_visuals,
                            build_obstacles_bounding_box)

# ── constants ────────────────────────────────────────────────────────────
TABLE_SURFACE_Z = 0.44
DEFAULT_BVOL_SCALE = 1.1   # 10 % inflation for bounding volumes


# =========================================================================
#  DATA CLASSES
# =========================================================================

@dataclass
class SceneObject:
    """
    Single source of truth for one rigid object in the scene.

    Attributes:
        label       : unique human-readable name (e.g. 'mug', 'cereal')
        shape       : 'sphere', 'box', or 'cylinder'
        size        : float (sphere radius)
                      | [lx, ly, lz]  (box full dims)
                      | [radius, height]  (cylinder)
        position_xy : [x, y] on the table — z is computed automatically
        rgba        : [r, g, b, a] colour
        z_override  : if set, use this as the object CENTRE z directly
        z_base      : if set, use this as the object BOTTOM z
                      (centre = z_base + half_height).
                      Ignored if z_override is also set.
                      Default behaviour (both None) = table_z + half_height.
        bvol_scale  : inflation factor for the bounding volume (default 1.1)
    """
    label:       str
    shape:       str
    size:        Union[float, List[float]]
    position_xy: List[float]
    rgba:        List[float] = field(default_factory=lambda: [0.7, 0.7, 0.7, 1.0])
    z_override:  Optional[float] = None
    z_base:      Optional[float] = None
    bvol_scale:  float = DEFAULT_BVOL_SCALE

    # ── derived helpers ──────────────────────────────────────────────────

    def half_height(self) -> float:
        """Distance from table surface to object centre."""
        if self.shape == 'sphere':
            return self.size                # radius
        elif self.shape == 'box':
            return self.size[2] / 2.0       # half of lz
        elif self.shape == 'cylinder':
            return self.size[1] / 2.0       # half of height
        else:
            raise ValueError(f"Unknown shape '{self.shape}'")

    def world_position(self, table_z: float = TABLE_SURFACE_Z) -> List[float]:
        """Full [x, y, z] with z auto-computed unless overridden."""
        x, y = self.position_xy
        if self.z_override is not None:
            z = self.z_override
        elif self.z_base is not None:
            z = self.z_base + self.half_height()
        else:
            z = table_z + self.half_height()
        return [x, y, z]

    def bvol_entry(self, table_z: float = TABLE_SURFACE_Z) -> dict:
        """
        Generate an OBSTACLE_BVOLS-compatible dict for this object,
        with dimensions inflated by self.bvol_scale.
        """
        s = self.bvol_scale
        pos = self.world_position(table_z)

        if self.shape == 'sphere':
            params = (self.size * s,)
        elif self.shape == 'box':
            lx, ly, lz = self.size
            params = (lx * s, ly * s, lz * s)
        elif self.shape == 'cylinder':
            r, h = self.size
            params = (r * s, h * s)
        else:
            raise ValueError(f"Unknown shape '{self.shape}'")

        return {
            'name':     self.label,
            'shape':    self.shape,
            'params':   params,
            'position': pos,
        }


@dataclass
class OpenBox:
    """
    An open-top box (5 wall panels) that objects can be dropped into.
    """
    label:    str
    position: List[float]          # [x, y, z] of floor centre
    inner_w:  float
    inner_d:  float
    inner_h:  float
    wall_t:   float = 0.015
    rgba:     List[float] = field(default_factory=lambda: [0.15, 0.40, 0.15, 1.0])
    bvol_scale: float = DEFAULT_BVOL_SCALE

    def bvol_entries(self) -> List[dict]:
        """
        Generate OBSTACLE_BVOLS-compatible dicts for the 5 panels,
        with dimensions inflated by self.bvol_scale.
        """
        s  = self.bvol_scale
        cx, cy, cz = self.position
        hw = self.inner_w / 2
        hd = self.inner_d / 2
        wt = self.wall_t
        ih = self.inner_h
        wall_z = cz + wt + ih / 2

        entries = []

        # Floor
        entries.append({
            'name':     f'{self.label}_floor',
            'shape':    'box',
            'params':   ((self.inner_w + 2*wt) * s,
                         (self.inner_d + 2*wt) * s,
                         wt * s),
            'position': [cx, cy, cz],
        })

        # Front wall (+x)
        entries.append({
            'name':     f'{self.label}_front',
            'shape':    'box',
            'params':   (wt * s,
                         (self.inner_d + 2*wt) * s,
                         ih * s),
            'position': [cx + hw + wt/2, cy, wall_z],
        })

        # Back wall (-x)
        entries.append({
            'name':     f'{self.label}_back',
            'shape':    'box',
            'params':   (wt * s,
                         (self.inner_d + 2*wt) * s,
                         ih * s),
            'position': [cx - hw - wt/2, cy, wall_z],
        })

        # Left wall (+y)
        entries.append({
            'name':     f'{self.label}_left',
            'shape':    'box',
            'params':   (self.inner_w * s,
                         wt * s,
                         ih * s),
            'position': [cx, cy + hd + wt/2, wall_z],
        })

        # Right wall (-y)
        entries.append({
            'name':     f'{self.label}_right',
            'shape':    'box',
            'params':   (self.inner_w * s,
                         wt * s,
                         ih * s),
            'position': [cx, cy - hd - wt/2, wall_z],
        })

        return entries


@dataclass
class DynamicObstacleConfig:
    """
    Configuration for a dynamic obstacle that spawns during animation.

    Dynamic obstacles don't exist at planning time — they appear
    mid-execution and trigger the rewire/self-motion pipeline.
    This dataclass stores the *recipe*, not the PyBullet body.

    Attributes:
        label       : identifier
        shape       : 'sphere' (only sphere supported by dynamicobstacle.py)
        radius      : object radius in metres
        speed       : metres per simulation step
        spawn_ratio : fraction of trajectory elapsed before spawning (0.0–1.0)
        stop_range  : (lo, hi) — fraction of EE path where the obstacle
                      picks a random stop point (e.g. (0.5, 0.9) = between
                      50% and 90% along the path)
        rgba        : visual colour
    """
    label:       str = 'dynamic_sphere'
    shape:       str = 'sphere'
    radius:      float = 0.055
    speed:       float = 0.06
    spawn_ratio: float = 0.30
    stop_range:  Tuple[float, float] = (0.50, 0.90)
    rgba:        List[float] = field(default_factory=lambda: [0.9, 0.2, 0.1, 1.0])

@dataclass
class SelfMotionTestConfig:
    """
    Configuration for a self-motion test obstacle.
 
    Unlike DynamicObstacleConfig (which targets the EE path), this
    spawns a sphere near a robot *link* at a specific waypoint along
    the already-planned path.  The exact position is computed at
    runtime by _find_best_obstacle_placement() using the robot's FK
    at the chosen waypoint.
 
    Attributes:
        label          : identifier
        radius         : sphere radius in metres
        waypoint_ratio : fraction along the optimised path where the
                         obstacle targets a link (0.0–1.0).
                         E.g. 0.6 = 60% through the path.
        spawn_ratio    : fraction of trajectory frames elapsed before
                         the obstacle appears (0.0–1.0).
                         Should be slightly before waypoint_ratio so the
                         obstacle is in place when the arm arrives.
        target_links   : list of link indices to try (in priority order).
                         Default [3, 2, 4] = upper arm / elbow area.
        rgba           : visual colour
    """
    label:          str = 'selfmotion_sphere'
    radius:         float = 0.055
    waypoint_ratio: float = 0.60
    spawn_ratio:    float = 0.45
    target_links:   List[int] = field(default_factory=lambda: [3, 2, 4])
    rgba:           List[float] = field(default_factory=lambda: [0.9, 0.1, 0.1, 0.8])
 



# =========================================================================
#  OBJECT CATALOG  — reusable templates (no positions)
# =========================================================================

CATALOG: Dict[str, dict] = {
    'small_box': dict(shape='box',      size=[0.10, 0.10, 0.14],
                      rgba=[0.72, 0.52, 0.30, 1.0]),
    'cereal':    dict(shape='box',      size=[0.08, 0.06, 0.22],
                      rgba=[0.85, 0.15, 0.15, 1.0]),
    'cup':       dict(shape='cylinder', size=[0.04, 0.12],
                      rgba=[0.95, 0.95, 0.95, 1.0]),
    'ball':      dict(shape='sphere',   size=0.04,
                      rgba=[0.80, 0.90, 0.10, 1.0]),
    'can':       dict(shape='cylinder', size=[0.035, 0.115],
                      rgba=[0.70, 0.70, 0.75, 1.0]),
    'book':      dict(shape='box',      size=[0.20, 0.14, 0.02],
                      rgba=[0.10, 0.20, 0.60, 1.0]),
    'wall':      dict(shape='box',      size=[0.35, 0.04, 0.45],
                      rgba=[0.80, 0.80, 0.75, 1.0]),
}


# =========================================================================
#  SCENE BUILDER
# =========================================================================

class SceneBuilder:
    """
    Accumulates objects, then spawns them all into PyBullet in one pass.
 
    Typical usage:
        sb = SceneBuilder()
        sb.add('cup',  [0.40, -0.28])
        sb.add('ball', [0.50,  0.05])
        sb.add_open_box(OpenBox(...))
        sb.spawn_all()
    """
 
    def __init__(self, table_z: float = TABLE_SURFACE_Z):
        self.table_z   = table_z
        self._objects:   List[SceneObject] = []
        self._open_boxes: List[OpenBox]    = []
        self._dynamic_obstacles: List[DynamicObstacleConfig] = []
        self._selfmotion_tests:  List[SelfMotionTestConfig]  = []
        self._body_ids:  List[int]         = []
        self._visual_ids: Optional[List[int]] = None
        self._spawned    = False
 
    # ── adding objects ───────────────────────────────────────────────────
 
    def add(self, template: str, position_xy: List[float],
            label: str | None = None, **overrides) -> SceneBuilder:
        """
        Place a catalog object at the given (x, y) position.
 
        Args:
            template    : key in CATALOG
            position_xy : [x, y]
            label       : optional custom label (defaults to template name)
            **overrides : override any catalog field (rgba, bvol_scale, etc.)
 
        Returns:
            self (for chaining)
        """
        if template not in CATALOG:
            raise KeyError(f"Unknown template '{template}'. "
                           f"Available: {list(CATALOG.keys())}")
 
        props = {**CATALOG[template], **overrides}
        obj = SceneObject(
            label       = label or f"{template}_{len(self._objects)}",
            shape       = props['shape'],
            size        = copy.deepcopy(props['size']),
            position_xy = list(position_xy),
            rgba        = list(props.get('rgba', [0.7, 0.7, 0.7, 1.0])),
            z_override  = props.get('z_override'),
            z_base      = props.get('z_base'),
            bvol_scale  = props.get('bvol_scale', DEFAULT_BVOL_SCALE),
        )
        self._objects.append(obj)
        return self
 
    def add_custom(self, obj: SceneObject) -> SceneBuilder:
        """Add a fully specified SceneObject (not from catalog)."""
        self._objects.append(obj)
        return self
 
    def add_open_box(self, box: OpenBox) -> SceneBuilder:
        """Add an open-top drop box to the scene."""
        self._open_boxes.append(box)
        return self
 
    def add_dynamic_obstacle(self, config: DynamicObstacleConfig = None,
                             **kwargs) -> SceneBuilder:
        """
        Register a dynamic obstacle that will spawn during animation.
 
        Can pass a full DynamicObstacleConfig or use keyword args:
            sb.add_dynamic_obstacle()                     # defaults
            sb.add_dynamic_obstacle(radius=0.07, speed=0.04)
            sb.add_dynamic_obstacle(DynamicObstacleConfig(...))
 
        Returns:
            self (for chaining)
        """
        if config is None:
            config = DynamicObstacleConfig(**kwargs)
        self._dynamic_obstacles.append(config)
        return self
 
    def get_dynamic_obstacles(self) -> List[DynamicObstacleConfig]:
        """Return the list of dynamic obstacle configs for this scene."""
        return list(self._dynamic_obstacles)
 
    def has_dynamic_obstacles(self) -> bool:
        """True if this scene includes any dynamic obstacles."""
        return len(self._dynamic_obstacles) > 0
 
    def add_selfmotion_test(self, config: SelfMotionTestConfig = None,
                            **kwargs) -> SceneBuilder:
        """
        Register a self-motion test obstacle.
 
        The obstacle will be placed near a robot link at runtime,
        after the path is planned, triggering self-motion avoidance.
 
            sb.add_selfmotion_test()                          # defaults
            sb.add_selfmotion_test(waypoint_ratio=0.5)        # mid-path
            sb.add_selfmotion_test(SelfMotionTestConfig(...))  # full config
 
        Returns:
            self (for chaining)
        """
        if config is None:
            config = SelfMotionTestConfig(**kwargs)
        self._selfmotion_tests.append(config)
        return self
 
    def get_selfmotion_tests(self) -> List[SelfMotionTestConfig]:
        """Return the list of self-motion test configs for this scene."""
        return list(self._selfmotion_tests)
 
    def has_selfmotion_tests(self) -> bool:
        """True if this scene includes any self-motion test obstacles."""
        return len(self._selfmotion_tests) > 0
 
    # ── spawning ─────────────────────────────────────────────────────────
 
    def spawn_all(self) -> SceneBuilder:
        """
        Spawn every registered object into the PyBullet simulation.
        Safe to call only once.
 
        Returns:
            self
        """
        if self._spawned:
            raise RuntimeError("Scene already spawned. "
                               "Create a new SceneBuilder for a new scene.")
 
        # Spawn open boxes first (they sit on the table surface)
        for box in self._open_boxes:
            ids = spawn_open_box(
                position = box.position,
                inner_w  = box.inner_w,
                inner_d  = box.inner_d,
                inner_h  = box.inner_h,
                wall_t   = box.wall_t,
                rgba     = box.rgba,
            )
            self._body_ids.extend(ids)
 
        # Spawn individual objects
        for obj in self._objects:
            body_id = add_obstacle(
                shape    = obj.shape,
                position = obj.world_position(self.table_z),
                size     = obj.size,
                rgba     = obj.rgba,
            )
            self._body_ids.append(body_id)
 
        self._spawned = True
        print(f"Scene spawned: {len(self._objects)} objects, "
              f"{len(self._open_boxes)} open boxes, "
              f"{len(self._body_ids)} PyBullet bodies total.")
        return self
 
    def build_visuals(self, initial_q=None) -> List[int]:
        """
        Create bounding volume visuals for both the robot links
        and the scene obstacles.
 
        Args:
            initial_q : (7,) joint config for initial placement of
                        robot link BVs.  Defaults to Panda neutral.
 
        Returns:
            visual_ids : list of robot link BV body ids
                         (same object that animate_path / update_bvol_visuals
                         expects)
        """
        if initial_q is None:
            initial_q = [0, 0, 0, -1.5708, 0, 1.5708, 0]
 
        # Robot link bounding volumes (cyan cylinders + orange hand box)
        self._visual_ids = build_bvol_visuals()
        update_bvol_visuals(self._visual_ids, initial_q, self.table_z)
 
        # Obstacle bounding volumes (red, from scene-generated bvol list)
        build_obstacles_bounding_box(self.get_obstacle_bvols())
 
        return self._visual_ids
 
    def get_visual_ids(self) -> Optional[List[int]]:
        """Return robot link BV visual ids, or None if build_visuals()
        hasn't been called yet."""
        return self._visual_ids
 
    # ── queries ──────────────────────────────────────────────────────────
 
    def get_obstacle_bvols(self) -> List[dict]:
        """
        Return the full bounding-volume list for the collision checker.
        Auto-generated from the same object definitions used for spawning.
        """
        bvols = []
        for box in self._open_boxes:
            bvols.extend(box.bvol_entries())
        for obj in self._objects:
            bvols.append(obj.bvol_entry(self.table_z))
        return bvols
 
    def get_body_ids(self) -> List[int]:
        """Return all PyBullet body ids created by spawn_all()."""
        return list(self._body_ids)
 
    def get_objects(self) -> List[SceneObject]:
        """Return the list of SceneObjects (not including open boxes)."""
        return list(self._objects)


# =========================================================================
#  NAMED SCENES
#
#  Each scene function receives a SceneBuilder, populates it, and
#  returns it.  This keeps definitions pure data — no PyBullet calls
#  happen until spawn_all().
# =========================================================================

SCENES: Dict[str, callable] = {}


def register_scene(name: str):
    """Decorator to register a named scene definition."""
    def decorator(fn):
        SCENES[name] = fn
        return fn
    return decorator


@register_scene("empty")
def _scene_empty(sb: SceneBuilder) -> SceneBuilder:
    """Bare table — nothing on it."""
    return sb


@register_scene("static")
def _scene_default(sb: SceneBuilder) -> SceneBuilder:
    """
    Recreation of the original build_scene() layout:
    6 table objects + open drop box + dividing wall.
    """
    # sb.add('wall',      [0.50,  -0.15], label='dividing_wall')

    sb.add('wall',      [0.50,  -0.14], label='dividing_wall', z_override=0.8)

    sb.add_open_box(OpenBox(
        label   = 'dbox',
        position = [-0.10, -0.45, sb.table_z],
        inner_w = 0.30, inner_d = 0.30, inner_h = 0.18,
    ))

    return sb




@register_scene("dynamic")
def _scene_default_dynamic(sb: SceneBuilder) -> SceneBuilder:
    """
    Default scene + one dynamic sphere that rolls in mid-animation.
    """
    _scene_default(sb)
    sb.add_dynamic_obstacle()   # all defaults from DynamicObstacleConfig
    return sb

@register_scene("selfmotion")
def _scene_selfmotion(sb: SceneBuilder) -> SceneBuilder:
    """
    Minimal scene for self-motion testing.
    The test obstacle is placed programmatically after planning,
    not as part of the scene definition.
    """
    # _scene_default(sb)
    sb.add_selfmotion_test(waypoint_ratio=0.70) 
    return sb



# =========================================================================
#  PUBLIC API
# =========================================================================

def load_scene(name: str = "default",
               table_z: float = TABLE_SURFACE_Z) -> SceneBuilder:
    """
    Create and populate a SceneBuilder for a named scene.
    Does NOT call spawn_all() — caller decides when to spawn.

    Args:
        name    : key in SCENES  ("empty", "default", "sparse", ...)
        table_z : robot base / table surface height

    Returns:
        SceneBuilder ready to be spawned
    """
    if name not in SCENES:
        raise KeyError(f"Unknown scene '{name}'. "
                       f"Available: {list(SCENES.keys())}")

    sb = SceneBuilder(table_z=table_z)
    return SCENES[name](sb)


def list_scenes() -> List[str]:
    """Return all registered scene names."""
    return list(SCENES.keys())
