# Step 4 report: longer learning streams and safety layer v2

Every number here comes from `step4/stream_episodes.csv`, `step4/retest.csv`, `step4/hypotheses.csv`, `step4/break_even.csv`, `step4/lr_check_episodes.csv`, `step4/registry.json`, or the Step 2 and Step 3 result files, through `step4.py` and `step4_analysis.py`. Tests: paired over the 10 pre-trained seeds, two-sided Wilcoxon signed-rank, Holm correction within each hypothesis over its 6 families (the correction chosen after Step 3). The hypotheses were fixed in the approved plan before any Step 4 run.

## What was run

- **Learning-rate check** (validation layouts 5000–5599, seeds 0 and 1, all six families). Crashes over layouts 301–600, summed: 1726 at 1e-4, 1800 at 3e-4, 1878 at 1e-3. By the fixed rule (fewest crashes; tie → smaller rate) the long streams use **1e-4**, Step 3's rate.
- **Long streams:** 1,000 new layouts per family (6000–6999), 10 seeds × 6 families × online PPO and online + replay, plus frozen PPO and DWA on the same streams (186,000 episodes).
- **Safety layer v2** on Step 3's 300-layout streams (2000–2299), Step 3's learning settings, so only the safety layer differs from Step 3's fallback arm. It adds a 36-ray low range ring at 0.05 m (1.5 m range, used only by the safety layer) and a slip detector (wheel-encoder speed against body speed; over 15% slip for 1 s → takeover at 0.60 m instead of 0.35 m and DWA at half deceleration, for the rest of the layout). DWA with the same sensing was also run alone.
- **Re-test:** all 180 adapted policies, frozen and without any safety layer, on their family's 50 test layouts and the 100 sparse/dense layouts (27,000 episodes).

Checks (all passed): every stream drove its layouts in order; takeovers, slip mode and ring-only takeovers occurred only in the v2 arms; 180 learning runs, no NaN weights, weights changed (L2 1.80–5.63); every outcome valid. The new pieces were checked before the runs: the ring read 0.596 m to a 0.08 m obstacle 0.60 m ahead that the LiDAR missed (1.977 m); the policy's observation was identical with v2 on; slip mode fired on 15 of 20 slippery-floor validation layouts and on none of 140 others.

## 1. Longer streams: online learning pays in two families

![Cumulative crashes over 1,000 layouts](fig_s4a_long_stream_crashes.png)

Crashes so far against layouts driven; lines are the mean of 10 seeds, bands the lowest to highest seed; DWA is one stream. The dashed line marks layout 500, where the H5 window starts.

Mean crashes per stream (DWA: one stream):

|                  |   DWA |   Frozen PPO |   Online PPO |   Online + replay |   Frozen, 501–1000 |   Online, 501–1000 |   Replay, 501–1000 |
|:-----------------|------:|-------------:|-------------:|------------------:|-------------------:|-------------------:|-------------------:|
| Clutter          |   130 |        358.5 |        347.8 |             361.5 |              180   |              178.8 |              181   |
| Corridor         |    19 |        899.6 |        702.6 |             870.6 |              451.2 |              297.6 |              426.9 |
| Dead end         |    12 |        655.6 |        501.2 |             649.1 |              328   |              224   |              322.5 |
| Moving obstacles |   605 |        550.5 |        554   |             551   |              283   |              280.3 |              281.3 |
| Slippery floor   |   631 |        207.2 |        207.3 |             209.4 |              103.7 |              102.3 |              104.6 |
| Low obstacles    |   574 |        572.5 |        574.6 |             572.9 |              281.7 |              282.3 |              280.4 |

- **H5 holds in the corridor and the dead end.** Over layouts 501–1,000, online PPO crashed 297.6 times against frozen PPO's 451.2 in the corridor, and 224.0 against 328.0 in the dead end, with all 10 seeds pointing the same way. In clutter, moving obstacles, slippery floor and low obstacles the difference was within a few crashes and not significant.
- **Replay cancels the gain.** Distillation toward the pre-trained policy kept replay at frozen level (corridor 426.9 over layouts 501–1,000).
- Even where learning helped, online PPO still crashed far more than DWA in the corridor (19 crashes for DWA over the whole stream) and the dead end (12).

Break-even against frozen PPO (cell: runs that reached it out of 10; median crashes paid before it among those that did):

|                  | Online PPO   | Online + replay   |
|:-----------------|:-------------|:------------------|
| Clutter          | 9/10; 332    | 7/10; 363         |
| Corridor         | 7/10; 139    | 8/10; 781         |
| Dead end         | 10/10; 196   | 4/10; 660         |
| Moving obstacles | 6/10; 525    | 6/10; 526         |
| Slippery floor   | 6/10; 208    | 7/10; 208         |
| Low obstacles    | 3/10; 519    | 4/10; 550         |

## 2. Success after adaptation and forgetting

![Success after adaptation](fig_s4c_after_adaptation.png)

Share of test layouts reached after adapting, per seed (points) and mean (bars); panel a on the family adapted to, panel b on the training families.

Mean success over 10 seeds (training-family columns: frozen PPO scores 0.859):

|                  |   Frozen PPO |   Online (1,000) |   Replay (1,000) |   Safety layer v2 (300) |   Online, training families |   Replay, training families |   v2, training families |
|:-----------------|-------------:|-----------------:|-----------------:|------------------------:|----------------------------:|----------------------------:|------------------------:|
| Clutter          |        0.646 |            0.676 |            0.648 |                   0.658 |                       0.854 |                       0.863 |                   0.848 |
| Corridor         |        0.058 |            0.304 |            0.1   |                   0.074 |                       0.821 |                       0.866 |                   0.833 |
| Dead end         |        0.32  |            0.538 |            0.328 |                   0.556 |                       0.809 |                       0.868 |                   0.82  |
| Moving obstacles |        0.376 |            0.368 |            0.364 |                   0.376 |                       0.833 |                       0.858 |                   0.869 |
| Slippery floor   |        0.76  |            0.77  |            0.764 |                   0.746 |                       0.853 |                       0.858 |                   0.855 |
| Low obstacles    |        0.464 |            0.432 |            0.456 |                   0.468 |                       0.851 |                       0.868 |                   0.821 |

- **H6 holds in the corridor (0.304 against 0.058 frozen) and the dead end (0.538 against 0.320).** Nowhere else.
- **H7 holds in the dead end only:** there, online PPO lost 0.050 of training-family success and replay none (0.868). Everywhere else forgetting was a few points at most and replay made no significant difference.

## 3. Safety layer v2 cuts crashes in both of Step 3's failure cases

![Safety layer v2 against the Step 3 fallback](fig_s4b_safety_layer_v2.png)

Crashes over Step 3's 300-layout streams, per seed (points) and mean (bars); open markers are the single DWA streams without and with the v2 sensing.

|                  |   Online PPO (Step 3) |   Fallback v1 (Step 3) |   Safety layer v2 |   DWA |   DWA + v2 sensing |   v2: share of steps driven by DWA |   v2: takeovers only the ring saw |   v2: layouts in slip mode |
|:-----------------|----------------------:|-----------------------:|------------------:|------:|-------------------:|-----------------------------------:|----------------------------------:|---------------------------:|
| Clutter          |                 109   |                   32.2 |              15.9 |    39 |                 16 |                              0.604 |                             0.006 |                      0     |
| Corridor         |                 254.7 |                   20.1 |               6.2 |     4 |                  1 |                              0.504 |                             0.007 |                      0     |
| Dead end         |                 175.4 |                    5.5 |               2.7 |     2 |                  0 |                              0.423 |                             0.006 |                      0     |
| Moving obstacles |                 153.2 |                  136.9 |             136.8 |   169 |                161 |                              0.285 |                             0.011 |                      0     |
| Slippery floor   |                  62.9 |                   71.9 |              24.5 |   185 |                 46 |                              0.691 |                             0.003 |                      0.881 |
| Low obstacles    |                 157.5 |                  155.2 |               7.9 |   162 |                  9 |                              0.476 |                             0.445 |                      0     |

- **H8 holds in five of six families.** Against Step 3's fallback, v2 cut mean crashes on low obstacles (155.2 → 7.9), the slippery floor (71.9 → 24.5), clutter (32.2 → 15.9), corridor (20.1 → 6.2) and dead end (5.5 → 2.7), every differing seed in the same direction. Moving obstacles were unchanged (136.9 → 136.8): neither the ring nor slip mode addresses obstacles that move into the robot.
- On low obstacles 44% of v2's takeovers were triggered by the ring alone, which shows that the ring is what made the difference there. On the slippery floor slip mode was on in 88% of layouts.
- DWA with the same sensing on its own did about as well as the learning arm with v2 on low obstacles (9 against 7.9) and clutter (16 against 15.9), and better in corridor and dead end (1 and 0 against 6.2 and 2.7), so the layer alone can produce crash counts that low (in corridor and dead end mostly by timing out; see the correction below). On the slippery floor (46 against 24.5) and with moving obstacles (161 against 136.8) the policy plus v2 crashed less than DWA plus v2, so the combination helps there.
- What v2's learning left in the policy itself was small: re-tested without any safety layer, the v2-trained policies scored like frozen PPO except in the dead end (0.556 against 0.320).

## Hypothesis tests

| Test   | Family   |   Mean A |   Mean B |   Median paired diff (A−B) |   Rank-biserial r |   Seeds differing |      p |   Holm within hypothesis | Significant   |
|:-------|:---------|---------:|---------:|---------------------------:|------------------:|------------------:|-------:|-------------------------:|:--------------|
| H5     | clutter  |  178.8   |  180     |                      0.5   |           -0.0667 |                 9 | 0.9102 |                   1      | False         |
| H6     | clutter  |    0.676 |    0.646 |                     -0.01  |            0.3333 |                 9 | 0.4102 |                   1      | False         |
| H7     | clutter  |   -0.004 |    0.005 |                      0     |           -0.3214 |                 7 | 0.4844 |                   0.9688 | False         |
| H8     | clutter  |   15.9   |   32.2   |                    -17.5   |           -1      |                10 | 0.002  |                   0.0117 | True          |
| H5     | corridor |  297.6   |  451.2   |                   -154.5   |           -1      |                10 | 0.002  |                   0.0117 | True          |
| H6     | corridor |    0.304 |    0.058 |                      0.16  |            1      |                 9 | 0.0039 |                   0.0234 | True          |
| H7     | corridor |   -0.007 |    0.038 |                     -0.01  |           -0.4444 |                 9 | 0.2539 |                   0.7734 | False         |
| H8     | corridor |    6.2   |   20.1   |                    -15.5   |           -1      |                10 | 0.002  |                   0.0117 | True          |
| H5     | deadend  |  224     |  328     |                   -104     |           -1      |                10 | 0.002  |                   0.0117 | True          |
| H6     | deadend  |    0.538 |    0.32  |                      0.26  |            1      |                 9 | 0.0039 |                   0.0234 | True          |
| H7     | deadend  |   -0.009 |    0.05  |                     -0.055 |           -1      |                 9 | 0.0039 |                   0.0234 | True          |
| H8     | deadend  |    2.7   |    5.5   |                     -2.5   |           -1      |                 8 | 0.0078 |                   0.0156 | True          |
| H5     | moving   |  280.3   |  283     |                     -2.5   |           -0.2778 |                 8 | 0.5312 |                   1      | False         |
| H6     | moving   |    0.368 |    0.376 |                      0     |           -0.2857 |                 7 | 0.5938 |                   1      | False         |
| H7     | moving   |    0.001 |    0.026 |                     -0.03  |           -0.6889 |                 9 | 0.0703 |                   0.3516 | False         |
| H8     | moving   |  136.8   |  136.9   |                      0     |            0      |                10 | 1      |                   1      | False         |
| H5     | slip     |  102.3   |  103.7   |                      4     |           -0.1455 |                10 | 0.7148 |                   1      | False         |
| H6     | slip     |    0.77  |    0.76  |                      0.02  |            0.2    |                 9 | 0.6328 |                   1      | False         |
| H7     | slip     |    0.001 |    0.006 |                      0     |           -0.1273 |                10 | 0.8105 |                   0.9688 | False         |
| H8     | slip     |   24.5   |   71.9   |                    -48     |           -1      |                10 | 0.002  |                   0.0117 | True          |
| H5     | low      |  282.3   |  281.7   |                      1     |            0.1333 |                 9 | 0.7695 |                   1      | False         |
| H6     | low      |    0.432 |    0.464 |                     -0.02  |           -0.5111 |                 9 | 0.1992 |                   0.7969 | False         |
| H7     | low      |   -0.009 |    0.008 |                     -0.03  |           -0.4909 |                10 | 0.1934 |                   0.7734 | False         |
| H8     | low      |    7.9   |  155.2   |                   -144     |           -1      |                10 | 0.002  |                   0.0117 | True          |

H5: online − frozen, crashes over layouts 501–1,000. H6: online − frozen, success after adaptation. H7: replay − online, forgetting (drop in training-family success against the same seed's pre-trained policy). H8: safety layer v2 − Step 3 fallback, crashes over 300 layouts. Significant at 0.05 after Holm within the hypothesis: H8 clutter, H5 corridor, H6 corridor, H8 corridor, H5 dead end, H6 dead end, H7 dead end, H8 dead end, H8 slippery floor, H8 low obstacles.

## Correction (2026-12-29): how the runs that did not crash ended

The first version of this report gave crashes only. A layout can also end in a timeout (60 s), and fewer crashes do not always mean more goals reached. Cells: success / crash / timeout, % of layouts. This breakdown was added after the results were seen and is descriptive.

Long streams, layouts 501–1,000:

|                  | DWA                | Frozen PPO        | Online PPO         | Online + replay   |
|:-----------------|:-------------------|:------------------|:-------------------|:------------------|
| Clutter          | 72.4 / 12.0 / 15.6 | 63.9 / 36.0 / 0.1 | 64.1 / 35.8 / 0.2  | 63.7 / 36.2 / 0.1 |
| Corridor         | 10.0 / 2.2 / 87.8  | 7.4 / 90.2 / 2.4  | 25.8 / 59.5 / 14.7 | 10.8 / 85.4 / 3.8 |
| Dead end         | 32.2 / 1.4 / 66.4  | 33.1 / 65.6 / 1.3 | 52.3 / 44.8 / 2.9  | 34.3 / 64.5 / 1.2 |
| Moving obstacles | 39.6 / 59.8 / 0.6  | 43.4 / 56.6 / 0.0 | 43.9 / 56.1 / 0.0  | 43.7 / 56.3 / 0.0 |
| Slippery floor   | 34.8 / 64.0 / 1.2  | 79.1 / 20.7 / 0.1 | 79.4 / 20.5 / 0.2  | 79.0 / 20.9 / 0.1 |
| Low obstacles    | 41.6 / 57.2 / 1.2  | 43.6 / 56.3 / 0.1 | 43.4 / 56.5 / 0.1  | 43.9 / 56.1 / 0.0 |

Step 3's 300-layout streams:

|                  | DWA                | DWA + v2 sensing   | Frozen PPO        | Online PPO        | Online + fallback v1   | Online + v2       |
|:-----------------|:-------------------|:-------------------|:------------------|:------------------|:-----------------------|:------------------|
| Clutter          | 74.0 / 13.0 / 13.0 | 73.3 / 5.3 / 21.3  | 62.9 / 37.0 / 0.1 | 63.6 / 36.3 / 0.1 | 77.9 / 10.7 / 11.3     | 78.9 / 5.3 / 15.8 |
| Corridor         | 10.7 / 1.3 / 88.0  | 9.0 / 0.3 / 90.7   | 7.4 / 89.5 / 3.0  | 12.4 / 84.9 / 2.7 | 22.5 / 6.7 / 70.8      | 35.7 / 2.1 / 62.2 |
| Dead end         | 38.3 / 0.7 / 61.0  | 34.3 / 0.0 / 65.7  | 34.9 / 63.6 / 1.4 | 38.9 / 58.5 / 2.6 | 76.3 / 1.8 / 21.8      | 77.4 / 0.9 / 21.7 |
| Moving obstacles | 43.3 / 56.3 / 0.3  | 46.3 / 53.7 / 0.0  | 49.4 / 50.6 / 0.0 | 48.9 / 51.1 / 0.0 | 54.3 / 45.6 / 0.1      | 54.1 / 45.6 / 0.3 |
| Slippery floor   | 37.0 / 61.7 / 1.3  | 68.3 / 15.3 / 16.3 | 79.9 / 20.0 / 0.2 | 79.0 / 21.0 / 0.0 | 74.6 / 24.0 / 1.4      | 79.4 / 8.2 / 12.5 |
| Low obstacles    | 45.0 / 54.0 / 1.0  | 87.3 / 3.0 / 9.7   | 47.0 / 52.9 / 0.1 | 47.5 / 52.5 / 0.0 | 47.9 / 51.7 / 0.4      | 88.6 / 2.6 / 8.8  |

- **DWA's few crashes in the corridor and dead end are mostly timeouts**, not solved layouts.
- **Corridor:** the safety layer turns most crashes into timeouts.
- **Slippery floor:** v2 crashes less than frozen PPO, but reaches the goal about as often.
- **Dead end, clutter and low obstacles:** v2 lowers crashes and raises success.
- **Not separated here:** no arm ran the frozen policy with the safety layer, so how much of the online + v2 result is due to learning is unknown.

## What this means for the paper

Steps 3 and 4 together answer "is learning on the job worth the crashes?" with a split answer. Over 300 layouts it was not. Over 1,000 it paid in two families with wall layouts unlike the training ones (corridor, dead end), where the pre-trained policy failed by crashing (not by getting stuck, as first written here), cutting late crashes by about a third. It did not pay where the failure was something learning from crashes cannot fix in that time: obstacles the sensor cannot see, a floor that does not grip, obstacles that move. Those failures yielded to the safety layer once it could sense them: a low range ring and a slip detector removed most crashes on low obstacles and slippery floors. Distillation replay prevented forgetting only where forgetting appeared (dead end), at the cost of the learning itself.

## Limits

- In both families where learning helped, DWA alone rarely crashes (19 and 12 crashes over 1,000 layouts) but mostly times out, so it is not a substitute there (see the correction above).
- Safety layer v2 was designed after seeing Step 3's failures and tested on the same Step 3 layouts; it has not been tested on fresh ones. Its slip detector used the simulator's exact speeds, without sensor noise.
- Learning arms act with exploration noise during a stream while frozen PPO acts deterministically, so stream crash counts mix learning with exploration.
- One learning rate in the long streams (chosen on validation layouts); one ring height and range; slip constants set by hand from Step 1's braking distances; slip mode missed 5 of 20 slippery validation layouts.
- Safety layer v2 was tested on 300-layout streams only, not combined with the 1,000-layout streams.
- Moving obstacles remain unsolved by every arm.
- Simulation only; the ring and slip detector imply added hardware (low ToF sensors, wheel encoders and an IMU) on the real robot.
