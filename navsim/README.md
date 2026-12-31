# navsim — 3D MuJoCo LiDAR rover simulator

Simulator of the study: a differential-drive rover with a
2D LiDAR, placed in unknown environments, comparing a classical planner (DWA), a frozen RL policy and
RL policies that keep learning.

## Requirements

Python 3, `mujoco` (tested 4.2.0), `gymnasium` (tested 1.4.0), `numpy`. Runs on CPU only.

## Robot model (assumed values, not measured on a robot)

| Part | Value | Where |
|---|---|---|
| Chassis | 0.30 × 0.20 × 0.08 m box, 2.0 kg | `config.py: RobotCfg` |
| Drive | two wheels, radius 0.04 m, track 0.24 m, frictionless front caster | `RobotCfg` |
| Limits | v ≤ 0.5 m/s (forward only), \|w\| ≤ 1.5 rad/s, 1.0 m/s², 3.0 rad/s² | `RobotCfg` |
| LiDAR | 72 beams (5°), 360°, plane 0.15 m above ground, range cap 3.5 m, 1 cm noise, 1 % dropout | `RobotCfg` |
| Control | 10 Hz; physics 200 Hz (MuJoCo, implicitfast) | `SimCfg` |
| Episode | ends on any robot–obstacle contact (crash), within 0.30 m of goal (success), or after 60 s | `SimCfg` |

## Environment families (`world.py`)

All in a 6 m × 6 m walled arena; start on the left, goal on the right. Every layout is deterministic for
`(family, layout_seed)` and is checked for a static path (grid search with obstacles inflated by the
robot radius + 5 cm).

| Family | Role | What is in it |
|---|---|---|
| `sparse` | training | 8 random boxes/cylinders, 0.15–0.35 m |
| `dense` | training | 16 random obstacles |
| `clutter` | unseen | 30 small obstacles, 0.10–0.22 m |
| `corridor` | unseen | 3 walls with alternating gaps (zig-zag) + 4 small obstacles |
| `deadend` | unseen | U-shaped trap opening toward the start, on the start–goal line |
| `moving` | unseen | 8 static + 5 obstacles moving back and forth |
| `slip` | unseen | dense layout, wheel friction 0.06–0.12, unequal motor response (0.7–1.0) |
| `low` | unseen | dense layout, ~40 % of obstacles 0.08 m tall: below the LiDAR plane, invisible to it |

Seed policy: evaluation layouts use seeds 0–49 of each family; DWA tuning uses seeds 1000–1014 of the
training families; RL training draws seeds ≥ 1,000,000.

## Use

```python
from navsim import RoverEnv, DWA
env = RoverEnv(families=("dense",), seed=0)
obs, info = env.reset(seed=0, options={"family": "deadend", "layout_seed": 3})
dwa = DWA(env.R)                       # new object per episode
done = False
while not done:
    scan = obs[:env.R.n_beams] * env.R.range_max
    dist, bearing = env.goal_vector()
    v, w = dwa.act(scan, dist, bearing, env.v, env.w)
    obs, reward, term, trunc, info = env.step(env.action_from_command(v, w))
    done = term or trunc
print(info)   # collision / success / final distance
```

Observation (77 values in [-1, 1]): 72 LiDAR ranges / 3.5 m, goal distance / 6 m, cos and sin of goal
bearing, current v / v_max, current w / w_max. Action: 2 values in [-1, 1] mapped to (v, w).

## Checks (`../step1_checks.py`)

LiDAR distances vs analytic geometry, commanded vs measured motion, crash detection, invisibility of low
obstacles, braking distance on low friction, determinism, and solvability of every family. Results are in
`../step1/registry.json`.

## Viewing in 3D

`python paper/scripts/watch_robot.py` in the top folder shows a drive. `python -m mujoco.viewer` opens the model files in `paper/robot_model/`.
