# Step 1 — 3D simulator and DWA baseline

**Status:** done. Checkpoint passed: DWA success >= 0.80 on the sparse training family (fixed before the run); measured 100%.

## What was built

`navsim/` is a 3D MuJoCo simulation of a differential-drive rover with a 72-beam 2D LiDAR, eight families of
environments and a mapless DWA planner. Robot numbers are placeholders until the real test robot is
designed. Settings and every number below are in `step1/registry.json`.

![Environment families](fig_s1_environment_families.png)

Environment families, layout seed 0 of each, in the 6 m × 6 m arena. a–b: training families; c–h: unseen
test families. Low obstacles (h) are 0.08 m tall, below the LiDAR's 0.15 m scan plane. The slippery floor
(g) differs from a dense layout only in wheel friction (0.06–0.12) and unequal motor response (0.7–1.0).

## Correctness checks (`step1_checks.py`)

- LiDAR against analytic distances (box face 2.2 m, walls 3.0 m and 0.6 m): largest error 0.0 m.
- Commanded vs measured motion: 0.30 → 0.299 m/s, 0.50 → 0.498 m/s, turn 1.00 → 0.986 rad/s, turn 1.50 → 1.485 rad/s.
- Crash detection: robot stopped at x = -0.348 m against a box face where about -0.35 m is expected; 0 false crashes in 200 steps of spinning in open space.
- Low obstacle: LiDAR straight ahead reads 3.5 m (it sees past the obstacle); driving into it counts as a crash: True.
- Braking from 0.5 m/s (ideal 0.125 m): friction 1.0 → 0.103 m, 0.12 → 0.149 m, 0.06 → 0.292 m.
- Same seed and actions give the same trajectory: True. All 8 families × 20 seeds reproducible and solvable.
- Speed: 1561 control steps per second on one core, resets included.

Bugs found and fixed on the way: the caster dragged at the floor's friction (MuJoCo uses the larger of two
frictions), which cut turning by about 20%; the slip family's low wheel friction was overridden by the floor
for the same reason; and three DWA faults (a 0 × ∞ that forbade stopping, parking in front of obstacles, and a
recovery dead-lock), fixed with a goal-progress term, a tuned safety margin and a committed recovery turn.

## DWA baseline

Tuned on training layouts only (sparse and dense, seeds 1000–1014; 720 episodes over 24 settings).
Chosen: safety margin 0.05 m, clearance weight 0.3,
heading weight 0.3, horizon 1.5 s; 90% success on the tuning layouts.
Evaluated on 50 fixed layouts per family (seeds 0–49; these same layouts will be used for every arm).

| Family | Role | Success (95% CI) | Crash | Timeout | Mean time to goal (s) |
|---|---|---|---|---|---|
| sparse | training | 100% (93–100) | 0% | 0% | 15.3 |
| dense | training | 76% (63–86) | 12% | 12% | 19.7 |
| clutter | unseen | 78% (65–87) | 10% | 12% | 20.9 |
| corridor | unseen | 16% (8–28) | 0% | 84% | 35.3 |
| deadend | unseen | 30% (19–44) | 4% | 66% | 29.7 |
| moving | unseen | 46% (33–60) | 54% | 0% | 14.1 |
| slip | unseen | 30% (19–44) | 68% | 2% | 20.2 |
| low | unseen | 44% (31–58) | 56% | 0% | 15.5 |

Success intervals are Wilson 95% intervals over 50 layouts. Per-episode outcomes are in `step1/dwa_eval.csv`
(rows: family, layout seed, outcome, steps, path length, smallest LiDAR reading).

What this shows: the mapless planner is reliable on simple layouts but fails in predictable ways where the
study needs room to learn: it times out in corridors and dead-end traps (no map to escape), and it crashes
into moving obstacles (it treats the scan as static), on a slippery floor (it brakes and turns as if it had
grip) and into low obstacles (it cannot see them).

## Limits of this step

- Robot numbers are placeholders; every stage is re-run once the real robot is measured.
- Goal direction comes from the simulator's true pose (on the real robot: overhead camera or odometry).
- No 3D rendering here (no OpenGL in the workspace); the MuJoCo viewer works on a machine with a display.
- Moving obstacles are left out of the solvability check, so a few moving layouts may be blocked at times.
