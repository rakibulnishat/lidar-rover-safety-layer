# Step 5 report: does learning add anything once the safety layer is on?

Numbers come from `stream_episodes.csv`, `retest.csv`, `hypotheses.csv` and `equivalence.csv` in this folder. The design, tests and margins were written in `DESIGN.md` before the runs. New in this step: 129,900 stream layouts and 18,000 final-test layouts, 10 pre-trained policies in each of 6 families.

**Update, 2026-12-30:** Step 6 repeated the corridor and dead-end comparison on new layouts. There, learning on top of the layer raised success in the dead end by 9.0 points (significant), and removing the takeover penalty did not help. See `step6/REPORT.md`. The text below is the report as first written.

## Answer

**In this setup the safety layer, not learning, produces the gains.** Adding the layer to the frozen policy raised success in five of six families and cut crashes in all six. Letting the policy keep learning on top changed success by less than 5 points during deployment in four families; in the corridor and dead end the result is inconclusive. In the final test with exploration off, moving obstacles were inconclusive too.

![Learning against the layer](fig_s5a_learning_vs_layer.png)

How layouts 501-1,000 ended, pooled over the 10 policies; the printed number is the share that reached the goal.

## The layer without learning (H9)

Success / crash / timeout, % of 650 layouts:

|                  | Frozen PPO        | Frozen PPO + layer   | DWA                | DWA + layer sensing   |
|:-----------------|:------------------|:---------------------|:-------------------|:----------------------|
| Clutter          | 64.1 / 35.8 / 0.1 | 74.6 / 6.3 / 19.0    | 72.2 / 12.9 / 14.9 | 69.2 / 6.0 / 24.8     |
| Corridor         | 7.2 / 90.2 / 2.5  | 32.5 / 1.9 / 65.6    | 11.1 / 2.0 / 86.9  | 9.8 / 0.6 / 89.5      |
| Dead end         | 32.7 / 65.9 / 1.4 | 72.6 / 1.0 / 26.5    | 31.1 / 1.2 / 67.7  | 26.9 / 0.8 / 72.3     |
| Moving obstacles | 43.6 / 56.4 / 0.0 | 47.0 / 52.8 / 0.2    | 40.2 / 59.4 / 0.5  | 42.0 / 57.7 / 0.3     |
| Slippery floor   | 79.7 / 20.2 / 0.1 | 79.8 / 11.9 / 8.4    | 35.1 / 63.7 / 1.2  | 68.6 / 19.2 / 12.2    |
| Low obstacles    | 43.8 / 56.1 / 0.0 | 86.0 / 3.0 / 11.0    | 43.5 / 55.4 / 1.1  | 84.9 / 2.2 / 12.9     |

- Success rose in clutter, corridor, dead end, moving obstacles and low obstacles, and did not change on the slippery floor. Crashes fell in every family (all Holm p = 0.0234).
- The corridor is still mostly unsolved: 65.6% of layouts time out.
- Moving obstacles are still mostly unsolved: 52.8% crash.
- Exploratory: all 10 policies with the layer reached more goals than DWA with the same sensing in every family, most clearly in the dead end (72.6% against 26.9%) and corridor (32.5% against 9.8%). Policy and planner do better together than either alone.

## Learning on top of the layer (H10, H11)

![Added by learning](fig_s5b_added_by_learning.png)

Change in success, learning minus frozen, both with the layer; mean and 90% interval over 10 policies, single policies in grey.

| Test   | Family           |   Mean difference |   90% CI low |   90% CI high |   p (TOST, Holm) | Within 5 points   |
|:-------|:-----------------|------------------:|-------------:|--------------:|-----------------:|:------------------|
| H10    | Clutter          |               0.3 |         -0.7 |           1.4 |           0      | True              |
| H10    | Corridor         |              -5.4 |        -10.4 |          -0.4 |           1      | False             |
| H10    | Dead end         |               7   |          1.2 |          12.8 |           1      | False             |
| H10    | Moving obstacles |              -0.5 |         -1.5 |           0.5 |           0      | True              |
| H10    | Slippery floor   |              -1.3 |         -2.8 |           0.2 |           0.0027 | True              |
| H10    | Low obstacles    |               0.3 |         -0.5 |           1.2 |           0      | True              |
| H11    | Clutter          |              -0.3 |         -2.4 |           1.8 |           0.0076 | True              |
| H11    | Corridor         |             -10   |        -17.1 |          -2.9 |           1      | False             |
| H11    | Dead end         |               7   |         -0.7 |          14.7 |           1      | False             |
| H11    | Moving obstacles |               2   |         -0.6 |           4.6 |           0.0944 | False             |
| H11    | Slippery floor   |              -1   |         -2.9 |           0.9 |           0.0078 | True              |
| H11    | Low obstacles    |               1   |         -0.8 |           2.8 |           0.0078 | True              |

- No difference between learning and frozen was significant in any family, for success or crashes.
- Without the layer, learning did help in two families (Step 4: corridor and dead end). With the layer on, that benefit is not established: the corridor points the other way (-5.4 points during deployment, -10.0 afterwards; p = 0.0195 before correction, 0.23 after), and the dead end varies widely between policies (+7.0, from -4.8 to +24.6).
- DWA drove less of the time once the policy learned in the corridor (38.3% of steps against 51.6%) and dead end (39.5% against 47.9%). The learning reward charges for each takeover, so the policy may have learned to avoid takeovers rather than to finish. This is a possible explanation that was not tested.

## Which part does the work (H12, H13)

Frozen policy, success / crash / timeout, % of 150 layouts:

|                  | No layer          | v1 (LiDAR only)    | + low ring        | + slip detector    | v2 (both)         |
|:-----------------|:------------------|:-------------------|:------------------|:-------------------|:------------------|
| Clutter          | 64.7 / 35.1 / 0.2 | 73.3 / 13.3 / 13.5 | 73.9 / 8.1 / 17.9 | 72.8 / 13.1 / 14.1 | 73.0 / 7.9 / 19.1 |
| Corridor         | 6.9 / 90.2 / 2.9  | 24.3 / 7.3 / 68.3  | 33.8 / 1.9 / 64.3 | 23.3 / 7.1 / 69.5  | 32.0 / 1.7 / 66.3 |
| Dead end         | 31.5 / 66.9 / 1.5 | 77.1 / 1.9 / 21.1  | 74.7 / 0.9 / 24.4 | 75.0 / 1.7 / 23.3  | 73.4 / 0.8 / 25.8 |
| Moving obstacles | 44.5 / 55.5 / 0.0 | 45.9 / 54.1 / 0.0  | 45.9 / 54.1 / 0.0 | 46.1 / 53.9 / 0.0  | 46.1 / 53.9 / 0.0 |
| Slippery floor   | 81.7 / 18.3 / 0.1 | 73.5 / 25.9 / 0.6  | 75.0 / 23.9 / 1.1 | 78.1 / 16.9 / 5.1  | 78.9 / 14.8 / 6.3 |
| Low obstacles    | 44.7 / 55.3 / 0.0 | 46.8 / 52.9 / 0.3  | 87.3 / 3.4 / 9.3  | 46.9 / 52.8 / 0.3  | 87.4 / 3.1 / 9.5  |

- **Low ring:** success on low obstacles 46.8% to 87.3%, corridor 24.3% to 33.8%; fewer crashes there and in clutter.
- **Slip detector:** crashes on the slippery floor 25.9% to 16.9%, success 73.5% to 78.1%. It cost 2.1 points of success in the dead end, through false alarms (slip mode was on in 3-5% of non-slippery layouts).
- v1 alone did worse than no layer on the slippery floor (descriptive); the slip detector recovers most of that.

## The slip detector had to be repaired

Step 4 gave it perfect speed readings. With sensor noise (0.01 m/s on wheel speed; 0.03 m/s and a 5% scale error on body speed; assumed values) it raised false alarms in 63% of normal validation layouts. The repaired rule had 4.3% false alarms and caught 75% of slippery layouts on separate validation layouts, and 73.7% in this test. Step 4's slippery-floor crash rate for the learning policy with the layer (8.2%) was therefore too optimistic; here it is 11.5% (different layouts).

## All tests

| Test   | Outcome   | Family           |   A, % |   B, % |   Mean A-B |   Rank-biserial r |      p |   p (Holm) | Significant   |
|:-------|:----------|:-----------------|-------:|-------:|-----------:|------------------:|-------:|-----------:|:--------------|
| H9     | success   | Clutter          |   74.6 |   64.1 |       10.5 |              1    | 0.002  |     0.0234 | True          |
| H9     | success   | Corridor         |   32.5 |    7.2 |       25.3 |              1    | 0.002  |     0.0234 | True          |
| H9     | success   | Dead end         |   72.6 |   32.7 |       39.9 |              1    | 0.002  |     0.0234 | True          |
| H9     | success   | Moving obstacles |   47   |   43.6 |        3.4 |              1    | 0.002  |     0.0234 | True          |
| H9     | success   | Slippery floor   |   79.8 |   79.7 |        0   |              0.02 | 1      |     1      | False         |
| H9     | success   | Low obstacles    |   86   |   43.8 |       42.2 |              1    | 0.002  |     0.0234 | True          |
| H9     | crash     | Clutter          |    6.3 |   35.8 |      -29.4 |             -1    | 0.002  |     0.0234 | True          |
| H9     | crash     | Corridor         |    1.9 |   90.2 |      -88.4 |             -1    | 0.002  |     0.0234 | True          |
| H9     | crash     | Dead end         |    1   |   65.9 |      -65   |             -1    | 0.002  |     0.0234 | True          |
| H9     | crash     | Moving obstacles |   52.8 |   56.4 |       -3.5 |             -1    | 0.002  |     0.0234 | True          |
| H9     | crash     | Slippery floor   |   11.9 |   20.2 |       -8.3 |             -1    | 0.002  |     0.0234 | True          |
| H9     | crash     | Low obstacles    |    3   |   56.1 |      -53.2 |             -1    | 0.002  |     0.0234 | True          |
| H10    | success   | Clutter          |   75.4 |   75.1 |        0.3 |              0.16 | 0.6836 |     1      | False         |
| H10    | success   | Corridor         |   27.3 |   32.7 |       -5.4 |             -0.56 | 0.1309 |     1      | False         |
| H10    | success   | Dead end         |   79.3 |   72.3 |        7   |              0.62 | 0.0898 |     0.9883 | False         |
| H10    | success   | Moving obstacles |   46.7 |   47.2 |       -0.5 |             -0.36 | 0.3828 |     1      | False         |
| H10    | success   | Slippery floor   |   78.7 |   80   |       -1.3 |             -0.45 | 0.2324 |     1      | False         |
| H10    | success   | Low obstacles    |   86   |   85.6 |        0.3 |              0.44 | 0.3125 |     1      | False         |
| H10    | crash     | Clutter          |    5.5 |    5.9 |       -0.3 |             -0.42 | 0.3359 |     1      | False         |
| H10    | crash     | Corridor         |    1.5 |    1.9 |       -0.5 |             -0.49 | 0.2266 |     1      | False         |
| H10    | crash     | Dead end         |    0.8 |    1   |       -0.2 |             -0.64 | 0.0801 |     0.9609 | False         |
| H10    | crash     | Moving obstacles |   53   |   52.5 |        0.5 |              0.31 | 0.4316 |     1      | False         |
| H10    | crash     | Slippery floor   |   11.5 |   11   |        0.5 |              0.2  | 0.6328 |     1      | False         |
| H10    | crash     | Low obstacles    |    2.4 |    2.9 |       -0.5 |             -0.38 | 0.3398 |     1      | False         |
| H11    | success   | Clutter          |   77.5 |   77.8 |       -0.3 |             -0.11 | 0.8359 |     1      | False         |
| H11    | success   | Corridor         |   22.8 |   32.8 |      -10   |             -0.82 | 0.0195 |     0.2344 | False         |
| H11    | success   | Dead end         |   74.7 |   67.7 |        7   |              0.58 | 0.1367 |     1      | False         |
| H11    | success   | Moving obstacles |   45.8 |   43.8 |        2   |              0.49 | 0.2266 |     1      | False         |
| H11    | success   | Slippery floor   |   77.6 |   78.6 |       -1   |             -0.44 | 0.2422 |     1      | False         |
| H11    | success   | Low obstacles    |   80.7 |   79.7 |        1   |              0.44 | 0.2695 |     1      | False         |
| H11    | crash     | Clutter          |    4.4 |    4.9 |       -0.5 |             -0.31 | 0.4414 |     1      | False         |
| H11    | crash     | Corridor         |    1.4 |    1.6 |       -0.2 |             -0.5  | 0.75   |     1      | False         |
| H11    | crash     | Dead end         |    0.6 |    0.4 |        0.2 |              0.25 | 0.7656 |     1      | False         |
| H11    | crash     | Moving obstacles |   54.2 |   56.1 |       -1.9 |             -0.44 | 0.2363 |     1      | False         |
| H11    | crash     | Slippery floor   |   12.1 |   12.1 |        0   |              0.08 | 0.875  |     1      | False         |
| H11    | crash     | Low obstacles    |    3.5 |    3.5 |        0   |              0.04 | 0.9102 |     1      | False         |
| H12    | success   | Clutter          |   73.9 |   73.3 |        0.7 |              0.15 | 0.7188 |     1      | False         |
| H12    | success   | Corridor         |   33.8 |   24.3 |        9.5 |              1    | 0.002  |     0.0234 | True          |
| H12    | success   | Dead end         |   74.7 |   77.1 |       -2.4 |             -0.6  | 0.1016 |     0.5078 | False         |
| H12    | success   | Moving obstacles |   45.9 |   45.9 |        0.1 |              0.17 | 0.7109 |     1      | False         |
| H12    | success   | Slippery floor   |   75   |   73.5 |        1.5 |              0.56 | 0.1211 |     0.5078 | False         |
| H12    | success   | Low obstacles    |   87.3 |   46.8 |       40.5 |              1    | 0.002  |     0.0234 | True          |
| H12    | crash     | Clutter          |    8.1 |   13.3 |       -5.1 |             -1    | 0.002  |     0.0234 | True          |
| H12    | crash     | Corridor         |    1.9 |    7.3 |       -5.4 |             -1    | 0.002  |     0.0234 | True          |
| H12    | crash     | Dead end         |    0.9 |    1.9 |       -0.9 |             -0.65 | 0.0742 |     0.4453 | False         |
| H12    | crash     | Moving obstacles |   54.1 |   54.1 |       -0.1 |             -0.17 | 0.7109 |     1      | False         |
| H12    | crash     | Slippery floor   |   23.9 |   25.9 |       -1.9 |             -0.78 | 0.0352 |     0.2461 | False         |
| H12    | crash     | Low obstacles    |    3.4 |   52.9 |      -49.5 |             -1    | 0.002  |     0.0234 | True          |
| H13    | success   | Clutter          |   72.8 |   73.3 |       -0.5 |             -1    | 0.0625 |     0.5    | False         |
| H13    | success   | Corridor         |   23.3 |   24.3 |       -1   |             -1    | 0.0156 |     0.1406 | False         |
| H13    | success   | Dead end         |   75   |   77.1 |       -2.1 |             -1    | 0.0039 |     0.043  | True          |
| H13    | success   | Moving obstacles |   46.1 |   45.9 |        0.2 |              1    | 0.25   |     1      | False         |
| H13    | success   | Slippery floor   |   78.1 |   73.5 |        4.5 |              1    | 0.0039 |     0.043  | True          |
| H13    | success   | Low obstacles    |   46.9 |   46.8 |        0.1 |              0.5  | 0.75   |     1      | False         |
| H13    | crash     | Clutter          |   13.1 |   13.3 |       -0.1 |             -0.05 | 1      |     1      | False         |
| H13    | crash     | Corridor         |    7.1 |    7.3 |       -0.2 |             -1    | 0.25   |     1      | False         |
| H13    | crash     | Dead end         |    1.7 |    1.9 |       -0.2 |             -1    | 0.25   |     1      | False         |
| H13    | crash     | Moving obstacles |   53.9 |   54.1 |       -0.2 |             -1    | 0.25   |     1      | False         |
| H13    | crash     | Slippery floor   |   16.9 |   25.9 |       -9   |             -1    | 0.002  |     0.0234 | True          |
| H13    | crash     | Low obstacles    |   52.8 |   52.9 |       -0.1 |             -1    | 0.5    |     1      | False         |

H9: frozen + layer against frozen. H10: learning + layer against frozen + layer. H11: the same, after deployment, exploration off. H12: ring only against v1. H13: slip detector only against v1. Two-sided Wilcoxon signed-rank over 10 policies, Holm within each hypothesis over 12 tests.

## Checks

All passed: run counts and layout order; the ring and slip mode acted only in arms that have them; 60 learning runs without NaN, all with changed weights (L2 3.12-7.99); valid outcomes. A faster version of the planner was used; it reproduced 240 Step 4 layouts and one full Step 4 learning run exactly.

## Limits

- One learning algorithm (PPO), one learning rate, one robot, 1,000 layouts. The result does not show that learning can never help on top of a safety layer.
- Sensor noise values are assumptions until measured on hardware.
- The slip-detector threshold (0.06 m/s) was picked by hand from five candidates on validation layouts.
- Simulation only.
