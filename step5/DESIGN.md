# Step 5 design, written 2026-12-29 before any Step 5 test run

**Question.** Once safety layer v2 is on, does learning during deployment add anything, and which part of v2 does the work?

**Layouts.** Streams use Step 4's 1,000 long-stream layouts (seeds 6000-6999). Step 4 drove them without a safety layer; no layer was ever run or tuned on them, and its frozen, online and DWA results there are reused. The exploration-free comparison uses new layouts 7000-7099. Validation layouts 5000-5599 were used only to repair the slip detector.

**Change to v2 since Step 4.** The slip detector now gets sensor noise: 0.01 m/s on wheel speed, 0.03 m/s and a 5% per-run scale error on body speed (my picks until the robot exists). With that noise Step 4's detector raised false alarms in 63% of non-slip validation layouts. Repaired detector: mean speed difference over 1 s above 0.06 m/s and above 15% of the wheel speed. On confirmation layouts 5100-5179 it had 4.3% false alarms (560 layouts) and detected 75% of slippery ones (80). Nothing else in v2 changed.

**Arms** (6 unseen families, 10 pre-trained policies each)
- frozen + v2, layouts 6000-6149 and 6500-6999 (a frozen policy does not change, so the middle ones are skipped)
- online + v2, layouts 6000-6999 in order, learning rate 1e-4 and all other Step 4 settings
- DWA + v2, same layouts as frozen + v2
- frozen + v1 (LiDAR only), frozen + ring only, frozen + slip detector only, layouts 6000-6149
- adapted policies (online + v2) and frozen policies, both with v2 on and exploration noise off, layouts 7000-7099. Step 4's online policies with v2 on are run too, descriptive only.

**Outcomes.** Two for every comparison: share of layouts where the goal was reached, and share that ended in a crash. Timeouts are always shown.

**Hypotheses**, paired over the 10 policies, two-sided Wilcoxon signed-rank, Holm within each hypothesis over its 12 tests (6 families x 2 outcomes)
- H9  frozen + v2 against frozen alone (layouts 6000-6149 and 6500-6999): the layer without learning
- H10 online + v2 against frozen + v2 (layouts 6500-6999): learning on top of the layer, during deployment
- H11 adapted against frozen policy, both + v2, exploration off (layouts 7000-7099): what was learned
- H12 ring only against v1; H13 slip detector only against v1 (layouts 6000-6149)

**No difference** is claimed for H10 or H11 only if the 90% t-interval of the mean paired difference in success lies within +/-5 points (two one-sided tests, Holm over the 6 families). Otherwise a non-significant result is reported as inconclusive.

Everything else computed from these runs is labelled exploratory.
