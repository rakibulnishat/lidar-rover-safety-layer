# Step 6 design, written 2026-12-30 before any Step 6 test run

Three extra tests for Paper 1. Robot, environments, policies, safety layer and learning settings are those of Step 5 unless stated. "Layer" means safety layer v2 (low ring, slip detector with sensor noise, DWA planner takes over).

**Layouts.** New ones, never used before: 8000-8999 (6 unseen families). Validation layouts 5200-5239 are used only to choose the front angle of the simple rule.

## Test A: is a planner needed, or does a simple rule do? (H15)

- **Stop-and-turn layer.** Same sensing and same trigger distances as the layer (0.35 m; 0.60 m after detected slip). When something is closer than that in front, the robot stops and turns in place at full rate toward the more open side until the front is clear; then the policy drives again.
- Front half-angle chosen from 30, 60 and 90 degrees on validation layouts with policies 0 and 1: highest mean success over the 6 families, tie broken by fewer crashes. The planner layer gets no new tuning, so the choice favours the simple rule.
- Arms: frozen policy alone, with the planner layer, with the stop-and-turn layer. 10 policies, layouts 8500-8799.
- **H15:** planner layer against stop-and-turn layer, success and crashes, 6 families (12 tests).
- **H9 again (H9r):** planner layer against no layer on these new layouts (12 tests).

## Test B: does the layer still help when the robot differs from the simulated one? (H16)

The policies are not retrained. One change at a time:

| Condition | Change |
|---|---|
| small | chassis length, width and track x 0.8 (planner knows the size) |
| large | the same x 1.2 (planner knows the size) |
| noisy | LiDAR and ring noise 0.03 m instead of 0.01 m, dropped beams 5% instead of 1% |
| delay100 | every command takes effect 0.1 s late |
| delay200 | every command takes effect 0.2 s late |
| heavy | chassis 4 kg instead of 2 kg |
| weak | acceleration and braking limit 0.5 m/s2 instead of 1.0; the planner still assumes 1.0 |

- Arms: frozen policy with and without the planner layer, 10 policies, layouts 8500-8549. The unchanged robot comes from Test A on the same layouts.
- **H16:** within each condition, layer against no layer, on each policy's mean over the 6 families: success and crashes (7 conditions x 2 = 14 tests). Results by family are descriptive.

## Test C: does the takeover penalty hold learning back? (H14)

- Corridor and dead end only, the two families where Step 5 left learning inconclusive.
- Arms: learning with the layer, with the takeover penalty (-0.1 per step, as in Step 5) and with no penalty. Both are run on the new stream 8000-8999, so the control arm is new too and is not the one that suggested the hypothesis. Same 10 policies and random seeds in both arms. The frozen policy with the layer is run on 8500-8999.
- **H14:** no penalty against penalty, layouts 8500-8999, success and crashes (2 families x 2 = 4 tests).
- **H10 again:** each learning arm against the frozen policy with the layer (H10r with penalty, H10n without), success and crashes (4 tests each).

## Statistics

Paired over the 10 policies, two-sided Wilcoxon signed-rank, Holm within each hypothesis. Success differences in H15, H14, H10r and H10n also get the equivalence test of Step 5 (two one-sided t tests, margin +/-5 points, Holm over the families). Timeouts are always shown. Everything else is labelled exploratory.

## Changes made after the validation runs and before any test run (2026-12-30)

- Validation gave 30 degrees by the rule above (mean success 57.9%, crashes 36.5%), but 60 degrees had far fewer crashes for slightly less success (54.4%, 10.6%). Both are therefore run. 30 degrees stays the arm chosen by the rule (H15); 60 degrees is a second comparison with its own 12 tests and Holm correction (H15b).
- Test A uses layouts 8500-8699 (200, not 300) to pay for the extra arm. The frozen policy with the layer in Test C still covers 8500-8999.

## Follow-up added after seeing Test B (2026-12-30), exploratory

Test B showed that the layer loses most of its benefit with a 0.1 s delay, and all of it with a 0.2 s delay or with half the braking. Question: does it come back when the planner knows?

- **Delay known:** the planner first predicts where the robot will be when its command takes effect, from the commands already sent, and plans from there. It takes over when the nearest reading, now or predicted, is under the trigger distance.
- **Braking known:** the planner uses the true limit of 0.5 m/s2.
- Same layouts (8500-8549), policies and sensing as Test B. Arms: delay100, delay200 and weak, each with the informed planner. Compared with the policy alone and with the uninformed layer. Because this was designed after seeing the results on the same layouts, it is reported as exploratory, with unadjusted and Holm-adjusted p-values (3 conditions x 2 outcomes x 2 comparisons = 12).
