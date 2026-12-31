# Step 3 report: learning on the job in six unseen families

Every number here comes from `step3/stream_episodes.csv`, `step3/retest.csv`, `step3/hypotheses.csv`, `step3/break_even.csv`, `step3/registry.json` or Step 2's `step2/frozen_eval.csv`, through the code in `step3_online.py` and `step3_analysis.py`.

## What was run

Each of the 10 PPO policies pre-trained in Step 2 (sparse and dense layouts only) was dropped into each of the six unseen families and drove the same 300 new layouts (seeds 2000–2299), in the same order, under five arms: DWA (tuned in Step 1, one stream per family because it is deterministic), frozen PPO, online PPO (updates every 512 steps from that single robot, learning rate 1e-4, batch 128, 5 epochs), online PPO with distillation replay toward the pre-trained policy (20 steps after each update on 50,000 stored training-family states), and online PPO with a DWA fallback (DWA drives whenever the nearest LiDAR reading is under 0.35 m, with a −0.1 reward each time). That is 246 streams and 73,800 episodes. Each of the 180 adapted policies was then frozen and re-tested, without the fallback, on its family's 50 test layouts and on the 100 sparse/dense test layouts (27,000 episodes).

Checks (all passed): every stream drove layouts 2000–2299 in order; the pilot's logged crash totals were reproduced from the episode logs; only the fallback arm logged fallback steps; all 180 learning runs logged 300 episodes, no NaN weights, and weights changed (L2 distance 1.12–5.51). No run had to be resumed.

## Crashes during deployment (primary outcome)

![Cumulative crashes during deployment](fig_s3a_cumulative_crashes.png)

Crashes so far against layouts driven, per family; lines are the mean of 10 seeds, bands the lowest to highest seed; DWA is one deterministic stream.

Crashes over the 300-layout stream, mean (lowest–highest seed):

|                  |   DWA | Frozen PPO      | Online PPO      | Online + replay   | Online + fallback   |   Fallback share of steps |
|:-----------------|------:|:----------------|:----------------|:------------------|:--------------------|--------------------------:|
| Clutter          |    39 | 111.0 (101–138) | 109.0 (90–132)  | 113.2 (103–133)   | 32.2 (22–41)        |                      0.59 |
| Corridor         |     4 | 268.6 (242–293) | 254.7 (215–275) | 268.0 (234–294)   | 20.1 (12–29)        |                      0.46 |
| Dead end         |     2 | 190.9 (109–256) | 175.4 (115–256) | 188.2 (105–253)   | 5.5 (3–12)          |                      0.43 |
| Moving obstacles |   169 | 151.8 (137–167) | 153.2 (145–165) | 153.6 (144–169)   | 136.9 (131–146)     |                      0.28 |
| Slippery floor   |   185 | 59.9 (48–70)    | 62.9 (52–76)    | 61.2 (45–75)      | 71.9 (56–86)        |                      0.32 |
| Low obstacles    |   162 | 158.8 (152–174) | 157.5 (148–170) | 160.6 (150–174)   | 155.2 (147–167)     |                      0.2  |

- **Online learning did not reduce crashes during deployment.** Online PPO and replay crashed about as often as frozen PPO in every family; the largest gap was in the corridor (254.7 against 268.6, median paired difference −14).
- **The fallback did the work where the LiDAR could see the danger.** It cut crashes against plain online PPO in clutter (32.2 against 109.0), corridor (20.1 against 254.7), dead end (5.5 against 175.4) and moving obstacles (136.9 against 153.2), with every seed that differed pointing the same way. DWA drove 20% to 59% of the fallback arm's steps.
- **Where it could not, it did not.** On low obstacles, which the LiDAR plane passes over, the fallback changed little (155.2 against 157.5). On the slippery floor it added crashes (71.9 against 62.9): DWA alone crashed 185 times there, because its plans assume grip that the floor does not give.
- In clutter, corridor and dead end the fallback arm ended close to DWA alone (32.2, 20.1, 5.5 against DWA's 39, 4, 2), so most of its benefit is DWA's.

## Success after adaptation and forgetting (secondary)

![Success after adaptation](fig_s3b_after_adaptation.png)

Share of test layouts reached after adapting, per seed (points) and mean (bars); panel a on the family adapted to, panel b on the training families.

Mean success over 10 seeds (first four columns: the family adapted to; last three: sparse+dense, where frozen PPO scores 0.859):

|                  |   Frozen PPO |   Online PPO |   Online + replay |   Online + fallback |   Online PPO, training families |   Online + replay, training families |   Online + fallback, training families |
|:-----------------|-------------:|-------------:|------------------:|--------------------:|--------------------------------:|-------------------------------------:|---------------------------------------:|
| Clutter          |        0.646 |        0.69  |             0.65  |               0.654 |                           0.874 |                                0.856 |                                  0.844 |
| Corridor         |        0.058 |        0.156 |             0.1   |               0.126 |                           0.844 |                                0.86  |                                  0.818 |
| Dead end         |        0.32  |        0.368 |             0.326 |               0.442 |                           0.853 |                                0.859 |                                  0.832 |
| Moving obstacles |        0.376 |        0.374 |             0.366 |               0.362 |                           0.86  |                                0.852 |                                  0.85  |
| Slippery floor   |        0.76  |        0.772 |             0.77  |               0.762 |                           0.863 |                                0.864 |                                  0.859 |
| Low obstacles    |        0.464 |        0.456 |             0.456 |               0.44  |                           0.854 |                                0.86  |                                  0.846 |

- The largest gain from adaptation was online PPO in the corridor (0.156 against 0.058 frozen). Elsewhere the change was within a few points either way, except the fallback-trained policy in the dead end (0.442 against 0.320 frozen), which no planned test compares with frozen PPO.
- Forgetting was small for every arm: training-family success stayed between 0.818 and 0.874 against 0.859 before adaptation. With so little forgetting, replay had nothing measurable to prevent.

## Hypothesis tests

Each test is paired over the 10 seeds, two-sided Wilcoxon signed-rank. The plan fixed Holm correction over all 30 tests. Before any test was run, that correction was found unable to pass any test: with 10 seeds the smallest possible two-sided p is 2/1024 ≈ 0.00195, above 0.05/30 ≈ 0.00167. A Holm correction within each hypothesis (over its 6 families) was proposed instead, before any test was run, and the author chose it on 2026-12-24. It is the correction used for the paper's claims; the all-30 version is kept below for transparency.

- Holm over all 30 tests (the plan as approved): 0 of 30 tests significant.
- Holm within each hypothesis (chosen): H3a in 5 families (fewer crashes with the fallback in clutter, corridor, dead end and moving obstacles; more on the slippery floor) and H1 in the corridor. Nothing else.

| Test   | Family   |   Mean A |   Mean B |   Median paired diff (A−B) |   Rank-biserial r |      p |   Holm within hypothesis |   Holm over all 30 |
|:-------|:---------|---------:|---------:|---------------------------:|------------------:|-------:|-------------------------:|-------------------:|
| H1     | clutter  |    0.69  |    0.646 |                      0.03  |            0.75   | 0.0938 |                   0.4688 |             1      |
| H2     | clutter  |  109     |  111     |                     -2     |           -0.3455 | 0.3613 |                   0.8672 |             1      |
| H3a    | clutter  |   32.2   |  109     |                    -78.5   |           -1      | 0.002  |                   0.0117 |             0.0586 |
| H3b    | clutter  |    0.654 |    0.69  |                     -0.01  |           -0.4222 | 0.2891 |                   1      |             1      |
| H4     | clutter  |    0.003 |   -0.015 |                      0.005 |            0.5278 | 0.2188 |                   1      |             1      |
| H1     | corridor |    0.156 |    0.058 |                      0.08  |            1      | 0.0039 |                   0.0234 |             0.1055 |
| H2     | corridor |  254.7   |  268.6   |                    -14     |           -0.8909 | 0.0098 |                   0.0586 |             0.2441 |
| H3a    | corridor |   20.1   |  254.7   |                   -243     |           -1      | 0.002  |                   0.0117 |             0.0586 |
| H3b    | corridor |    0.126 |    0.156 |                     -0.03  |           -0.3333 | 0.4258 |                   1      |             1      |
| H4     | corridor |   -0.001 |    0.015 |                     -0.01  |           -0.5556 | 0.1523 |                   0.9141 |             1      |
| H1     | deadend  |    0.368 |    0.32  |                      0.07  |            0.2778 | 0.5469 |                   1      |             1      |
| H2     | deadend  |  175.4   |  190.9   |                    -12     |           -0.6889 | 0.0703 |                   0.2812 |             1      |
| H3a    | deadend  |    5.5   |  175.4   |                   -170.5   |           -1      | 0.002  |                   0.0117 |             0.0586 |
| H3b    | deadend  |    0.442 |    0.368 |                      0.07  |            0.4    | 0.2871 |                   1      |             1      |
| H4     | deadend  |    0     |    0.006 |                     -0.005 |           -0.1091 | 0.7871 |                   1      |             1      |
| H1     | moving   |    0.374 |    0.376 |                     -0.01  |           -0.1429 | 0.7969 |                   1      |             1      |
| H2     | moving   |  153.2   |  151.8   |                      1     |            0.2667 | 0.5039 |                   0.8672 |             1      |
| H3a    | moving   |  136.9   |  153.2   |                    -16.5   |           -1      | 0.0039 |                   0.0117 |             0.1055 |
| H3b    | moving   |    0.362 |    0.374 |                     -0.01  |           -0.2    | 0.6602 |                   1      |             1      |
| H4     | moving   |    0.007 |   -0.001 |                      0.005 |            0.3611 | 0.3906 |                   1      |             1      |
| H1     | slip     |    0.772 |    0.76  |                      0.01  |            0.1556 | 0.7227 |                   1      |             1      |
| H2     | slip     |   62.9   |   59.9   |                      4     |            0.7333 | 0.0508 |                   0.2539 |             1      |
| H3a    | slip     |   71.9   |   62.9   |                     10     |            0.8182 | 0.0195 |                   0.0391 |             0.4688 |
| H3b    | slip     |    0.762 |    0.772 |                      0.01  |           -0.2    | 0.6211 |                   1      |             1      |
| H4     | slip     |   -0.005 |   -0.004 |                     -0.005 |           -0.0222 | 0.9922 |                   1      |             1      |
| H1     | low      |    0.456 |    0.464 |                     -0.02  |           -0.1111 | 0.7969 |                   1      |             1      |
| H2     | low      |  157.5   |  158.8   |                     -3.5   |           -0.4    | 0.2891 |                   0.8672 |             1      |
| H3a    | low      |  155.2   |  157.5   |                     -0.5   |           -0.2364 | 0.5391 |                   0.5391 |             1      |
| H3b    | low      |    0.44  |    0.456 |                     -0.01  |           -0.3889 | 0.3672 |                   1      |             1      |
| H4     | low      |   -0.001 |    0.005 |                     -0.01  |           -0.2222 | 0.5859 |                   1      |             1      |

H1: online − frozen, success on the family's test layouts. H2: online − frozen, stream crashes. H3a: fallback − online, stream crashes. H3b: fallback − online, success after adaptation. H4: replay − online, forgetting (drop in sparse+dense success). A non-significant H3b difference is not evidence that the fallback costs nothing in later success: no equivalence margin was fixed.

## Break-even crash count

For each learning run: the crashes paid before its 50-episode moving success rate first stayed above frozen PPO's (same seed, same stream) for the rest of the stream. Cell: runs that reached break-even out of 10; median crashes paid among those that did.

|                  | Online PPO   | Online + replay   | Online + fallback   |
|:-----------------|:-------------|:------------------|:--------------------|
| Clutter          | 6/10; 92     | 3/10; 99          | 10/10; 10           |
| Corridor         | 9/10; 153    | 8/10; 238         | 9/10; 5             |
| Dead end         | 6/10; 124    | 4/10; 194         | 10/10; 1            |
| Moving obstacles | 5/10; 145    | 3/10; 153         | 8/10; 92            |
| Slippery floor   | 4/10; 62     | 5/10; 52          | 3/10; 62            |
| Low obstacles    | 4/10; 132    | 2/10; 131         | 6/10; 146           |

Against DWA instead of frozen PPO, see `step3/break_even.csv` (reference = dwa).

## What this means for the paper

The question was whether learning on the job pays for its crashes. In this setting it did not. Over 300 layouts, plain online PPO neither crashed less during deployment nor generalised much better afterwards. Replay had no forgetting to prevent. What cut crashes was a classical planner taking over near obstacles. It helped only where the sensor could see the hazard, and it hurt where the planner's model of the robot was wrong (low friction).

## Limits

- 300 layouts per family (22,186 to 167,173 control steps per learning run) and one robot per run. Longer streams, larger learning rates or several robots sharing experience might change H1 and H2. None of these was tried, and trying them now would be a new, separately planned experiment.
- One fallback distance (0.35 m) and one replay method (distillation); the plan named the alternatives (other distances, EWC).
- The re-test runs the adapted policy without the fallback, so it measures what the policy learned, not the deployed system.
- Simulation only (MuJoCo); the Gazebo cross-check and the real robot are later steps.
