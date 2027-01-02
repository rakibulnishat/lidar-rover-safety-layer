# Reinforcement learning or a safety layer?

Code, trained policies, results and video for the paper **"Reinforcement learning or a safety layer? A simulation study of a LiDAR robot in environments it was not trained for"** by Md. Rakibul Hasan Nishat.

A simulated wheeled robot drives to a goal with a LiDAR and a policy trained by reinforcement learning. In places that it was not trained for, it often crashes. The study compares two remedies on the same layouts: the policy **keeps learning**, or a **safety layer** hands control to a classical planner near obstacles. The layer also has two sensors that the policy lacks, a low range ring and a wheel-slip detector.

![Example runs: the policy alone and with the safety layer](docs/examples.gif)

*Example runs picked for contrast, not typical rates. Blue: the policy drives. Orange: the planner has taken over. Full video: [videos/example_runs.mp4](videos/example_runs.mp4).*

## Check it in a few minutes

You need Python 3.13 and `gcc`. This was tested on Linux. On Windows use WSL; macOS was not tested.

```
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` does four things and prints PASS or FAIL for each:

1. unpacks the stored results of all runs,
2. drives 60 of these runs again and compares outcome and length,
3. puts all 895,651 rows of results into one naming scheme,
4. recomputes every results table of the paper (Tables 6 to 13 and A1 to A11) and compares each value.

Add `--figures` to draw all figures again.

## Main results

All results come from simulation, with ten independently trained policies.

- **The safety layer brings most of the gain.** It cut crashes in all six unseen environments, for example from 90.2% to 1.9% in corridors, and raised the share of goals reached in five of them. With the LiDAR alone it cut crashes in three of the six and raised them on the slippery floor (exploratory test).
- **Learning adds a smaller gain in one place.** On top of the layer it reached 7.0 points more goals in dead ends in the main experiment (not significant) and 9.0 points more in a repeat on new layouts (p = 0.008).
- **The planner must know the robot.** A command delay of 0.2 s or half the expected braking removes most or all of the layer's benefit. With half the braking, crashes came back to 10.8% (10.0% on the unchanged robot) only when the planner knew the braking and took over earlier. Fewer goals were reached.
- **With a wrong position estimate the layer still prevents crashes, but goals are lost.** When the estimate drifted by 2% of the distance driven, 12.7% of runs crashed with the layer and 51.8% without it. A robot that stops where it believes the goal to be then reached it in 31.7% of runs, against 66.3% with the exact position.

![How runs ended](paper/figures/fig8_outcomes.png)

## Limits

- Simulation only. Robot sizes, speed limits and sensor noise are assumed, not measured.
- One learning method (PPO), one planner and one kind of robot.
- No map and no SLAM. The robot knows the direction of its goal exactly, except in the position-error test.
- With the layer, many corridor runs end by timeout, and about half of the runs with moving obstacles still crash.

## Repeat an experiment

```
python run_experiment.py list                    all experiments, with the section of the paper and the time needed
python run_experiment.py position --only 4       4 jobs of the position-error test
python run_experiment.py position --processes 8  the whole test
```

Each new run is compared with the stored one. The work is done in the folder `rerun/`, so the stored results are never overwritten. Together the experiments need roughly 60 hours on one processor core. No graphics card is needed.

With the package versions in `requirements.txt`, the checked runs repeated exactly on the computer of the study. Another processor can round differently. Single runs may then differ, and the shares should be compared instead.

## Watch the robot

On a computer with a screen:

```
python paper/scripts/watch_robot.py --family deadend --layout 6002
python paper/scripts/watch_robot.py --family deadend --layout 6002 --layer
```

The first command ends in a crash, the second reaches the goal. Environments are `sparse`, `dense` (training), `clutter`, `corridor`, `deadend`, `moving`, `slip` and `low` (unseen). Without a screen, add `--no-window`.

## What is where

| Path | Content |
|---|---|
| `reproduce.py`, `run_experiment.py` | Check everything; repeat experiments |
| `navsim/` | Simulator: robot, sensors, environments, planner |
| `step1_*.py` to `step8.py` | The experiments |
| `step*_analysis.py` | Statistical tests of each step |
| `step1/` to `step8/` | Results of each step. `runs.zip` and the large CSV files hold single runs, `DESIGN.md` the plan written before the runs (steps 5 to 8), `REPORT.md` a working report |
| `step2/ppo_seed*_2000k.zip` | The ten trained policies |
| `paper/tables/` | The values of the results tables in the paper |
| `paper/figures/` | The figures of the paper, numbered as in the paper |
| `paper/scripts/` | Scripts for tables, figures, pictures and video |
| `paper/robot_model/` | The robot and one scene per environment as MuJoCo files |
| `videos/` | The video of the paper's supplementary material |

| Step | Experiment | Section of the paper |
|---|---|---|
| 1 | Checks of the simulator, tuning of the planner | 3.6, 4.1 |
| 2 | Training of the ten policies | 4.1 |
| 3 | Earlier experiment with 300 layouts | 3.11 |
| 4 | Learning without the layer, 1,000 layouts; learning rate; first version of the new layer | 3.5, 3.11, 4.2 |
| 5 | Safety layer with and without learning, and each part of it | 4.3 to 4.6 |
| 6 | Stop-and-turn rule, changed robots, takeover penalty | 4.7, 4.8, 4.10 |
| 7 | Stopping condition | 4.9 |
| 8 | Position error | 4.11 |

The step reports are working notes. Where they differ from the paper, the paper is right; `CHANGES.md` lists the corrections.

Names in the raw files: `frozen` no learning; `online` learning; `replay` learning with replay; `fallback` and `v1` the layer with the LiDAR only; `v2` the final safety layer; `dwa` the planner alone; `collision` crashed; `timeout` 60 s without reaching the goal. `paper/scripts/build_run_data.py` translates them into the names used in the paper.

## Policies after learning

The 220 policies saved after learning (148 MB) are not in the repository itself. If they are not on its [release page](https://github.com/rakibulnishat/lidar-rover-safety-layer/releases), the author sends them on request (`policies_step4.zip`, `policies_step5.zip`, `policies_step6.zip`). Put them into the top folder and run `python unpack_results.py`. They are needed only for the experiments `final-test` and `without-layer-after`.

## Licence

MIT, see [LICENSE](LICENSE).
