# Step 6 report: three extra tests for Paper 1

Numbers come from `hypotheses.csv`, `outcomes_*.csv`, `informed_tests_exploratory.csv` and `registry.json` in this folder. The design was written in `DESIGN.md` before the runs; changes made on the way are listed there. New layouts 8000-8999. 145,000 runs: 96,000 with frozen policies, 40,000 while learning, 9,000 in the follow-up.

## Answer

1. **A simple stop-and-turn rule does not fully replace the planner.** With a narrow view it crashes more in 4 of 6 environments; with a wide view it reaches fewer goals in 4 of 6. In the dead end and with moving obstacles the wide view does about as well.
2. **The layer works on robots of another size, weight or noise level, but not with a command delay or weaker brakes that its planner does not know about.**
3. **The takeover penalty does not hold learning back.** Removing it did not help. The earlier explanation is not supported.
4. **Correction to Step 5.** On these new layouts, learning on top of the layer raised success in the dead end by 9.0 points (Holm p = 0.0078; all 10 policies improved). Step 5 found +7.0 points there, not significant. In the corridor there is still no clear effect.

## Test A: simple rule against the planner layer (H15, H15b, H9r)

![Simple rule](../docs/figures/fig11_simple_rule.png)

Success / crash / timeout, % of 200 layouts, 10 policies: see `outcomes_simple_rule.csv`.

- Planner against narrow rule: fewer crashes in clutter (-15.3 points), corridor (-63.9), dead end (-30.4) and low obstacles (-20.0); more success in the dead end (+11.0) and with low obstacles (+10.5).
- Planner against wide rule: more success in clutter (+24.3), corridor (+13.9), on the slippery floor (+43.1) and with low obstacles (+5.5). On the slippery floor the wide rule crashed less (1.0% against 10.2%) but reached only 39.3% of goals.
- The layer against no layer repeated Step 5's result: more success and fewer crashes in all 6 environments, now including success on the slippery floor (+2.8, p = 0.031).

## Test B: changed robots (H16)

![Changed robots, success](../docs/figures/fig12a_changed_robot_success.png)

![Changed robots, crashes](../docs/figures/fig12b_changed_robot_crashes.png)

Means over 6 environments. With the layer, crashes fell by 38.7 to 45.2 points on the smaller, larger, noisier and heavier robots. With a 0.1 s delay they fell by only 15.3 points. With a 0.2 s delay the layer made things worse (crashes +3.7, success -6.7). With half the braking there was no significant difference.

**Follow-up, exploratory.** When the planner knew the delay, crashes were 15.2% (0.1 s) and 16.8% (0.2 s), close to the 13.9% of the unchanged robot. When it knew the weaker braking, crashes were 44.0% against 55.1% for the ordinary layer. This follow-up was designed after seeing the results, on the same layouts.

## Test C: the takeover penalty (H14, H10r, H10n)

![Penalty, corridor](../docs/figures/fig13a_penalty_corridor.png)

![Penalty, dead end](../docs/figures/fig13b_penalty_deadend.png)

- No penalty against penalty: success -2.3 points in the corridor and -4.0 in the dead end, neither significant and neither shown to be within 5 points.
- Without the penalty the planner drove more (corridor 52.8% of steps against 42.3%; dead end 43.9% against 38.5%), so the penalty does teach the policy to avoid takeovers, but that did not cost success.
- Learning with the penalty against the frozen policy, both with the layer: corridor +2.5 (not significant), dead end +9.0 (p = 0.0078).

## Checks

All passed: run counts, layout order, no duplicates, no takeovers without a layer, 40 learning runs without NaN and with changed weights. Before the runs, the new code reproduced 144 frozen runs and 120 learning layouts of Steps 4 and 5 exactly, and the informed planner equalled the ordinary one when nothing was changed.

## Limits

- The narrow and wide views are two settings of one simple rule; other simple rules were not tried.
- Doubling the chassis weight barely changed the stopping distance (0.104 m against 0.103 m), so it says little about heavy loads.
- The penalty was tested at 0.1 and 0 only, in two environments.
- Simulation only.
