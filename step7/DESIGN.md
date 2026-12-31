# Step 7 design, written 2026-12-30 before any Step 7 test run

**Why.** Step 6 left two loose ends. (1) The informed planner was designed after seeing Test B and tested on the same layouts, so it was exploratory. (2) With half the braking, knowing the braking helped only partly. A stopping condition worked out afterwards may explain this: to stop before contact from full speed v the takeover distance d must satisfy

    d > r + v * tau + v^2 / (2 b)

with r the planning radius, tau the command delay and b the true braking limit. With r = 0.20 m, v = 0.5 m/s, b = 1.0 m/s2 and no delay the right side is 0.325 m, below the 0.35 m in use. It is 0.375 m (delay 0.1 s), 0.425 m (delay 0.2 s) and 0.450 m (b = 0.5 m/s2), all above 0.35 m.

**Test.** Lengthen the takeover distance by the amount the change adds to the right side, so that the spare distance is the same as on the unchanged robot:

    extra = v * tau + (v^2 / 2) * (1 / b_true - 1 / b_assumed)   ->   0.05, 0.10 and 0.125 m

The same extra is added to the takeover distance after a detected slip (0.60 m). Nothing else changes.

**Arms**, for each of delay100, delay200 and weak (as in Step 6): no layer; ordinary layer; ordinary layer + longer distance; informed planner; informed planner + longer distance. For the unchanged robot: no layer; ordinary layer; ordinary layer with 0.125 m added (what a longer distance costs when it is not needed).

**Layouts.** 9000-9049 of the six unseen families. Never used before. 10 pre-trained frozen policies. 18 arms x 6 x 10 x 50 = 54,000 runs.

**Outcomes.** Each policy's mean over the six families: share that reached the goal, share that crashed. Timeouts are always shown.

**Hypotheses**, paired over the 10 policies, two-sided exact Wilcoxon signed-rank, Holm within each hypothesis (3 conditions x 2 outcomes = 6 tests)
- H17 informed planner against ordinary layer (confirms the exploratory result of Step 6 on new layouts)
- H18 ordinary layer with longer distance against ordinary layer (is distance alone enough?)
- H19 informed planner with longer distance against informed planner (does distance add anything once the planner knows?)

The cost of the longer distance on the unchanged robot, results by family, and every other comparison are descriptive.

## Change made during the runs, before any result was opened (2026-12-30)

The runs were slower than planned, so the layouts were cut from 50 to 30 per environment (9000-9029): 18 arms x 6 x 10 x 30 = 32,400 runs. The files finished before the change hold 50 layouts; only 9000-9029 are analysed. Arms, policies, outcomes and tests are unchanged.
