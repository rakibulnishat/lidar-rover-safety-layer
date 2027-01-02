# Changes of 2026-12-30

1. **Tie handling in the signed-rank tests.** `step3_analysis.paired_test` subtracted rounded shares, and floating-point noise then split tied differences. 18 of 324 printed p- and r-values were slightly off, for example p = 0.961 instead of 0.703 (Holm) for crashes in the dead end, learning with the layer against the frozen policy with the layer. No result changed between significant and not significant. The function now rounds after subtracting. `step5/hypotheses.csv`, `step6/hypotheses.csv` and `step6/informed_tests_exploratory.csv` were computed again and agree with an independent implementation that enumerates all sign patterns. The tables printed inside the older `REPORT.md` files, and those in `step3/hypotheses.csv` and `step4/hypotheses.csv`, still show the earlier values. The paper's tables are the correct ones.
2. **Step 7 added:** `step7/DESIGN.md`, `step7.py`, `step7_analysis.py` and results. It tests the informed planner and a longer takeover distance on new layouts 9000-9029 (32,400 runs).

# Changes of 2026-12-31

1. **Step 8 added:** a test with a drifting position estimate on new layouts 10000-10049 (24,000 runs).
2. **`paper/`** (was `paper1/`): the tables and figures are those of the current paper, numbered as in the paper. `make_tables.py` recomputes all 19 results tables from single runs and compares them with the paper.
3. **`reproduce.py` and `run_experiment.py` added.** Steps 1 to 5 had no command to start them.
4. **`requirements.txt`:** the listed version of Pillow could not be installed from the public package index.

# Changes of 2027-01-02

1. **Table 13** now also gives the planned second outcome of step 8: what happens when a run ends where the robot believes the goal to be. It was computed on 2026-12-31 (`step8/outcomes.csv`, columns `b_...`) but the paper showed only the share of false arrivals.
2. **Table A7** has a new block, the LiDAR-only layer against no layer on 150 layouts. It is exploratory.
3. **`paper/scripts/replay_takeovers.py`** and its output `step7/takeovers.csv` added: the 313 takeovers of Section 3.9.
4. **`step8/DESIGN.md`** is kept as it was written. It gives the odometry errors of Borenstein and Feng as 232 to 423 mm, which includes two experiments with altered wheels. The paper uses the other six, 310 to 403 mm.
5. The plans of steps 3 and 4 are not in the repository. Their reports refer to an approved plan.
