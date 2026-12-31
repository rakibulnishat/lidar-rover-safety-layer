# Step 8 design, written 2026-12-31 before any Step 8 test run

**Question.** Everywhere else the robot knows its exact position. Does the safety layer still help when the robot's estimate of its own position drifts?

**Error model.** The goal's distance and bearing are computed from an estimated pose; the LiDAR, the low ring and the slip detector are untouched.
- Position error: a vector that grows by p metres for each metre driven, in one direction that is drawn at random for each layout and fixed during the run. After L metres the error is p*L.
- Heading error: grows by 2p/8 rad per metre (0.29, 0.72 and 1.43 deg/m), with a random sign. Over 8 m of straight driving such a heading error alone would shift a dead-reckoned position sideways by p*8 m, the same size as the position error.
- The same layout has the same direction and sign in every arm and at every level.

**Levels.** p = 0 (exact), 2 %, 5 % and 10 % of the distance driven. Borenstein and Feng (UMBmark, Table I) measured systematic odometry errors of 232 to 423 mm after a 16 m square path before calibration, that is 1.5 to 2.6 %. 2 % stands for that; 5 % and 10 % are my picks for worse odometry. The levels were fixed before any run.

**Arms.** 4 levels x (no layer, safety layer). 10 frozen pre-trained policies, nominal robot. Nothing is retrained and the layer is not changed.

**Layouts.** 10000-10049 of the six unseen environments, never used before. 4 x 2 x 6 x 10 x 50 = 24,000 runs.

**Outcomes.**
- Primary, the rule used in the rest of the study: the run ends when the robot is truly within 0.30 m of the goal (reached), on contact (crashed) or after 60 s (timed out). Each policy's mean over the six environments: share reached, share crashed. Timeouts are always shown.
- Secondary, descriptive: a robot without a goal sensor stops when it believes that it has arrived. The first moment at which the estimated distance is below 0.30 m is recorded with the true distance. Under this rule a run ends there, and counts as reached if the robot had truly entered the goal area by then, and as "stopped off target" otherwise.

**Hypotheses**, paired over the 10 policies, two-sided exact Wilcoxon signed-rank test, Holm within each hypothesis (3 levels x 2 outcomes = 6 tests)
- H20 safety layer against no layer at each error level
- H21 with the layer, each error level against the exact position
The exact-position pair (layer against no layer), the change in the layer's benefit with the error, results by environment and the secondary outcome are descriptive.
