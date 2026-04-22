# Hybrid Trajectory Replanning for Franka Panda in PyBullet

A simulation of hybrid trajectory replanning for a 7-DoF Franka Panda robot arm, implemented in PyBullet. The system combines **Bidirectional RRT (BiRRT)** path planning with two online replanning strategies — **local path rewiring** for dynamic obstacles and **arm-angle self-motion** for link-level avoidance — based on:

> Li et al., *"Hybrid Trajectory Replanning-Based Dynamic Obstacle Avoidance for Physical Human-Robot Interaction"*, JIRS 2021.

---

## Demo

| Mode | Description |
|------|-------------|
| `--scene static --optimizedpath` | Panda navigates a cluttered table using the CBS-optimised path |
| `--scene dynamic --optimizedpath` | A sphere rolls onto the path mid-execution and triggers local BiRRT rewiring |
| `--scene selfmotion --optimizedpath` | A near-link obstacle triggers null-space self-motion to swing the elbow clear |

---

## Features

- **Bidirectional RRT-Connect** — dual-tree planner in 7D joint space with configurable step size and iteration budget
- **CBS Path Optimisation** — shortcutting algorithm (Algorithm 1) using a swept Collision Bounding Shape (CBS) to prune redundant waypoints
- **Quintic Polynomial Trajectories** — smooth position/velocity/acceleration profiles with Eq. 13 boundary conditions and adaptive per-segment timing; Eq. 14 used for continuity-preserving transition on mid-execution replanning
- **Dynamic Obstacle Rewiring** — path bounding-volume cylinders are tested against the incoming sphere BV in real time; a local BiRRT replans only the affected segment and splices it back
- **Arm-Angle Self-Motion (Algorithm 2)** — detects link-level proximity with inflated CBVs (1.3×), computes the arm angle ψ around the S→W axis, and uses null-space IK to rotate the elbow away without disturbing the end-effector pose
- **Modular Scene System** — named scenes registered via decorator; scene objects are single-source-of-truth for both PyBullet spawning and collision-checker bounding volumes
- **Per-run Trajectory Plots** — joint position, velocity, and acceleration vs. time saved to `plots/` on exit

---

## Project Structure

```
.
├── simulate.py          # Entry point — argument parsing, scene setup, animation loop
├── src/
│   ├── config.py        # All shared constants (joint limits, RRT params, sim Hz)
│   ├── birrt.py         # BiRRT planner, quintic trajectory generator (Eq. 13 & 14)
│   ├── pathoptimize.py  # CBS shortcutting optimiser (Algorithm 1)
│   ├── collision.py     # Pure-NumPy BV intersection tests (cylinder/box/sphere)
│   ├── boundingvolume.py# FK, link bounding volumes, path cylinder BVs
│   ├── rewire.py        # Dynamic obstacle detection and local BiRRT rewiring
│   ├── selfmotion.py    # Arm-angle self-motion pipeline (Steps 1–5, Algorithm 2)
│   ├── dynamicobstacle.py # Moving sphere that rolls onto the planned path
│   ├── scene.py         # Scene registry and SceneBuilder dataclass API
│   ├── obstacle.py      # PyBullet obstacle spawning helpers
│   └── plot.py          # Matplotlib trajectory visualisation
└── plots/               # Auto-created on exit; stores raw_path.png, optimised_path.png
```

---

## Requirements

- Python 3.8+
- [PyBullet](https://pybullet.org) — `pip install pybullet`
- NumPy — `pip install numpy`
- Matplotlib — `pip install matplotlib`

Install all at once:

```bash
pip install pybullet numpy matplotlib
```

> **macOS note:** PyBullet rendering through Metal can be slow. The simulation compensates by rendering at ~60 fps regardless of the simulation frequency (240 Hz).

---

## Running the Simulation

```bash
python simulate.py --scene <SCENE> [--rawpath | --optimizedpath]
```

### Flags

| Flag | Description |
|------|-------------|
| `--rawpath` | Animate the raw BiRRT output (many small waypoints) |
| `--optimizedpath` | Animate the CBS-shortcut path (fewer, smoother waypoints) |
| `--scene NAME` | Select a named scene (see below) |

### Available Scenes

| Scene | Description |
|-------|-------------|
| `empty` | Bare table, no obstacles |
| `static` | Cluttered table: open drop-box + dividing wall |
| `dynamic` | `static` + a red sphere that rolls onto the path mid-execution, triggering local rewiring |
| `selfmotion` | A sphere is placed near a robot link after planning, triggering arm-angle self-motion avoidance |

### Examples

```bash
# Plan and animate on a cluttered table
python simulate.py --scene static --optimizedpath

# Watch the dynamic obstacle trigger a local path rewire
python simulate.py --scene dynamic --optimizedpath

# Watch the arm swing its elbow to avoid a near-link obstacle
python simulate.py --scene selfmotion --optimizedpath

# Compare the raw vs optimised path side-by-side
python simulate.py --scene static --rawpath
python simulate.py --scene static --optimizedpath
```

After the animation finishes, press **Ctrl-C** in the terminal to disconnect PyBullet and generate trajectory plots in `plots/`.

---

## Configuration

All tunable parameters are in `src/config.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `STEP_SIZE` | `0.20` rad | RRT extension step size |
| `MAX_ITER` | `5000` | Maximum BiRRT iterations |
| `GOAL_THRESH` | `0.10` rad | Tree connection threshold |
| `CBS_STEPS` | `10` | Interpolation steps for CBS swept-volume check |
| `SIM_HZ` | `240` | PyBullet simulation frequency |
| `SEG_DURATION` | `3.0` s | Base duration per trajectory segment |
| `COLLISION_MARGIN` | `0.0` m | Safety margin around obstacles |

---


