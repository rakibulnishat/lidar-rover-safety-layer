# Changes of 2026-12-30

1. **Tie handling in the signed-rank tests.** `step3_analysis.paired_test` subtracted rounded shares, and floating-point noise then split tied differences. 18 of 324 printed p- and r-values were slightly off, for example p = 0.961 instead of 0.703 (Holm) for crashes in the dead end, learning with the layer against the frozen policy with the layer. No result changed between significant and not significant. The function now rounds after subtracting. `step5/hypotheses.csv`, `step6/hypotheses.csv` and `step6/informed_tests_exploratory.csv` were computed again and agree with an independent implementation that enumerates all sign patterns. The tables printed inside the older `REPORT.md` files, and those in `step3/hypotheses.csv` and `step4/hypotheses.csv`, still show the earlier values. The paper's tables are the correct ones.
2. **Step 7 added:** `step7/DESIGN.md`, `step7.py`, `step7_analysis.py` and results. It tests the informed planner and a longer takeover distance on new layouts 9000-9029 (32,400 runs).

# Changes of 2026-12-31

1. **Step 8 added:** a test with a drifting position estimate on new layouts 10000-10049 (24,000 runs).
2. **`paper/`** (was `paper1/`): the tables and figures are those of the current paper, numbered as in the paper. `make_tables.py` recomputes all 19 results tables from single runs and compares them with the paper.
3. **`reproduce.py` and `run_experiment.py` added.** Steps 1 to 5 had no command to start them.
4. **`requirements.txt`:** the listed version of Pillow could not be installed from the public package index.
