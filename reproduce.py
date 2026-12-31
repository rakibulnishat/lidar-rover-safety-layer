"""Check the study from end to end with one command (1 to 3 minutes):

    python reproduce.py              unpack the runs, drive some of them again, recompute every results table of the paper
    python reproduce.py --figures    the same, and draw the figures again into paper/figures/

It does not repeat all 895,651 runs. README.md says how to repeat an experiment in full."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [("Unpack the runs", ["unpack_results.py"]),
         ("Drive logged runs again", ["check_install.py"]),
         ("Collect all runs in one naming scheme", ["paper/scripts/build_run_data.py"]),
         ("Recompute Tables 6 to 13 and A1 to A11", ["paper/scripts/make_tables.py", "--check"])]
FIGURES = [("Numbers behind Figures 6, 8 and 9", ["paper/scripts/paper_data.py"]),
           ("Draw Figures 1 to 9", ["paper/scripts/make_figures_1_to_9.py"]),
           ("Draw Figures 10 to 15", ["paper/scripts/make_figures_10_to_15.py"])]
result = []
for title, cmd in STEPS + (FIGURES if "--figures" in sys.argv else []):
    print(f"\n=== {title}", flush=True)
    result.append((title, subprocess.run([sys.executable, *cmd], cwd=HERE).returncode == 0))
print("\n=== Summary")
for title, ok in result:
    print(f"{'PASS' if ok else 'FAIL'}  {title}")
sys.exit(0 if all(ok for _, ok in result) else 1)
