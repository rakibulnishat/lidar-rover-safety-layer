# Position-error test: does the safety layer still help when the robot is not sure where it is?

**Yes.** At every error level the layer cut crashes and raised the share of goals reached. The layer kept crashes nearly constant. Goals reached fell once the error passed 2% of the distance driven, and time-outs replaced them.

![Position-error test](position_error_test.png)

Means over six environments and ten policies, with the standard deviation over policies. 24,000 runs on layouts never used before.

| Position error | Layer | Reached (%) | Crashed (%) | Timed out (%) |
|---|---|---|---|---|
| 0 (exact) | no | 48.0 | 51.1 | 1.0 |
| 0 (exact) | yes | 66.3 | 12.8 | 20.9 |
| 2% | no | 47.3 | 51.8 | 0.9 |
| 2% | yes | 66.2 | 12.7 | 21.1 |
| 5% | no | 45.9 | 53.0 | 1.1 |
| 5% | yes | 59.5 | 13.2 | 27.3 |
| 10% | no | 24.7 | 72.2 | 3.1 |
| 10% | yes | 39.1 | 14.3 | 46.5 |

## Tests planned before the runs
Exact Wilcoxon signed-rank test over ten policies, Holm-corrected within each block of six; 95% intervals.

| Comparison | Error | Goals reached (points) | p | Crashed (points) | p |
|---|---|---|---|---|---|
| Layer against no layer | 2% | +18.9 (16.1 to 21.8) | 0.012 | -39.2 (-41.8 to -36.6) | 0.012 |
| Layer against no layer | 5% | +13.6 (10.8 to 16.4) | 0.012 | -39.8 (-42.1 to -37.4) | 0.012 |
| Layer against no layer | 10% | +14.4 (10.8 to 18.1) | 0.012 | -57.9 (-62.1 to -53.7) | 0.012 |
| With the layer, against exact position | 2% | -0.0 (-1.9 to 1.8) | 1.000 | -0.1 (-0.9 to 0.6) | 1.000 |
| With the layer, against exact position | 5% | -6.7 (-8.8 to -4.7) | 0.012 | +0.4 (-0.4 to 1.2) | 0.932 |
| With the layer, against exact position | 10% | -27.1 (-30.9 to -23.4) | 0.012 | +1.5 (0.7 to 2.4) | 0.023 |

## What the levels mean
The position error grows by 2, 5 or 10% of the distance driven, in one random direction per layout, and the heading error by 0.29, 0.72 or 1.43 degrees per metre. With the layer, the error at the end of a run had a median of 0.12, 0.31 and 0.87 m. 2% is close to the 1.9 to 2.5% (310 to 403 mm after a 16 m path) that Borenstein and Feng (UMBmark, 1996) measured for wheel odometry before calibration. An earlier version of this report said 1.5 to 2.6%, which wrongly included two of their runs with deliberately altered wheels. 5% and 10% are assumed.

## A robot that stops when it believes it has arrived
The runs above end when the robot is truly within 0.30 m of the goal, as in the rest of the paper. A robot that must rely on its own estimate would often stop outside that circle: with the layer in 34.9, 43.2 and 49.8% of runs at 2, 5 and 10% error, at a median true distance of 0.37, 0.48 and 0.66 m. At 2% that is a near miss of a few centimetres. Without the layer the shares were 23.3, 29.2 and 37.5%. This part is descriptive.

## Limits
- The error is simulated. No SLAM or odometry software was run.
- It is a steady drift. Sudden jumps, as when a SLAM system loses its place, were not tested.
- The same level is used on every floor, although wheel odometry would be worse on the slippery one.
- Only the frozen policies were tested, not the learning ones.
- With moving obstacles the layer gave no clear benefit at 0, 2 and 5% error on these layouts.

## Checks
- With zero error the new code reproduced 72 of 72 earlier runs exactly.
- The estimate was rebuilt by hand over one run of 600 steps and agreed.
- All means and p-values were recomputed with separately written code.
- 48 of 48 re-run drives identical.
- The plan was written before the runs (step8/DESIGN.md); no level, layout or test was changed afterwards.
