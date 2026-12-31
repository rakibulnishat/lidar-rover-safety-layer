"""Turn the raw run files of steps 1 to 8 into 18 clean tables with one naming scheme (one row = one run), in paper/run_data/.
They hold the same runs as Supplementary Data 1 of the paper. Run from the top folder, after unpack_results.py:
    python paper/scripts/build_run_data.py"""
import glob, os
import pandas as pd

OUT = "paper/run_data"
ENV = {"sparse": "Sparse", "dense": "Dense", "clutter": "Clutter", "corridor": "Corridor", "deadend": "Dead end", "moving": "Moving obstacles", "slip": "Slippery floor", "low": "Low obstacles"}
END = {"success": "reached", "collision": "crashed", "timeout": "timed out"}
BASE = {"frozen": "frozen", "online": "learning", "replay": "learning with replay", "dwa": "planner alone"}
ROBOT = {"nominal": "unchanged robot", "delay100": "commands 0.1 s late", "delay200": "commands 0.2 s late", "heavy": "twice the chassis mass", "large": "20% larger",
         "noisy": "3x range noise, 5% dropped beams", "small": "20% smaller", "weak": "half acceleration and braking"}
LAYER = {"none": "no layer", "planner": "safety layer", "stopturn30": "stop-and-turn, narrow", "stopturn60": "stop-and-turn, wide", "stopturn90": "stop-and-turn, 90 degrees",
         "informed": "safety layer, informed planner", "planner_long": "safety layer, longer distance", "informed_long": "safety layer, informed planner and longer distance"}


def read(p):
    f = sorted(glob.glob(p))
    if not f:
        raise SystemExit(f"{p} not found. Run python unpack_results.py first.")
    return pd.concat([pd.read_csv(x, low_memory=False) for x in f], ignore_index=True)


def save(d, name, condition, extra=()):
    d = d.copy(); d["condition"] = condition
    d["environment"], d["outcome"], d["layout"] = d.family.map(ENV), d.outcome.map(END), d.layout_seed
    if "seed" in d:
        d["policy"] = d.seed
    if "fallback_steps" in d:
        d["planner_steps"] = d.fallback_steps
    c = [x for x in ("condition", "environment", "policy", "layout", "outcome", "steps", "planner_steps", "cautious", *extra) if x in d]
    assert d[["condition", "environment", "outcome"]].notna().all().all(), name
    d[c].to_csv(f"{OUT}/{name}.csv", index=False)
    print(f"{name:42s}{len(d):9,d} runs")
    return len(d)


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    n += save(read("step2/train_episodes.csv"), "01_pretraining", "pre-training", ["timesteps_at_flush"])
    d = read("step2/frozen_eval.csv"); n += save(d[d.model.str.startswith("seed")], "02_frozen_50_test_layouts", "frozen")
    m3 = {**BASE, "fallback": "learning + LiDAR-only layer"}
    d = read("step3/stream_episodes.csv"); n += save(d, "03_earlier_experiment_deployment", d.arm.map(m3))
    d = read("step3/retest.csv"); d["fam_adapted"] = d.adapted_on.map(ENV); n += save(d, "04_earlier_experiment_after_learning", d.arm.map(m3), ["fam_adapted"])
    s4 = read("step4/stream_episodes.csv")
    d = s4[s4.experiment == "v2"]; n += save(d, "05_first_version_of_new_layer", d.arm.map({"fallback2": "learning + first version of new layer", "dwa2": "planner alone, first version of new sensing"}))
    m5 = {**BASE, "dwa_v2": "planner alone with layer sensing", "frozen_v1": "frozen + LiDAR-only layer", "frozen_ring": "frozen + LiDAR-only layer + low ring",
          "frozen_slip": "frozen + LiDAR-only layer + slip detector", "frozen_v2": "frozen + safety layer", "online_v2": "learning + safety layer"}
    d = pd.concat([read("step5/stream_episodes.csv"), s4[(s4.experiment == "long") & (s4.arm == "replay")]]); n += save(d, "06_main_deployment", d.arm.map(m5))
    d = read("step4/retest.csv"); d["fam_adapted"] = d.adapted_on.map(ENV)
    n += save(d, "07_after_learning_without_layer", d.arm.map({**BASE, "fallback2": "learning + first version of new layer"}), ["fam_adapted"])
    d = read("step5/retest.csv")
    n += save(d, "08_final_test_exploration_off", d.arm.map({"frozen": "frozen + safety layer", "online": "learned without layer, tested with safety layer", "online_v2": "learned with safety layer, tested with safety layer"}))
    d = read("step6/frozen_episodes.csv"); d["robot"] = d.cond.map(ROBOT); n += save(d, "09_simple_rule_and_changed_robots", "frozen, " + d.arm.str.split("_").str[1].map(LAYER), ["robot"])
    d = read("step6/informed_episodes.csv"); d["robot"] = d.cond.map(ROBOT); n += save(d, "10_informed_planner_exploratory", "frozen, " + d.layer.map(LAYER), ["robot"])
    d = read("step6/learning_episodes.csv"); n += save(d, "11_takeover_penalty", d.arm.map({"learn_penalty": "learning + safety layer, with penalty", "learn_nopenalty": "learning + safety layer, no penalty"}))
    d = read("step7/runs/*.csv"); d["robot"], d["analysed"] = d.cond.map(ROBOT), d.layout_seed < 9030; n += save(d, "12_stopping_condition", "frozen, " + d.arm.map(LAYER), ["robot", "analysed"])
    n += save(read("step4/lr_check_episodes.csv"), "13_validation_learning_rate", "learning", ["lr"])
    d = read("step6/runs/val_*.csv"); n += save(d, "14_validation_stop_and_turn_angle", "frozen, " + ("stopturn" + d.angle.astype(int).astype(str)).map(LAYER))
    p = ["p_safety_margin", "p_w_clear", "p_w_heading", "p_horizon"]
    n += save(read("step1/dwa_tuning.csv"), "15_tuning_dynamic_window_planner", "planner alone", p)
    n += save(read("step1/dwa_eval.csv"), "16_planner_alone_50_test_layouts", "planner alone")
    d = read("step5/slip_detector_check2.csv"); d["family"] = d.family.map(ENV); d.to_csv(f"{OUT}/17_validation_slip_detector.csv", index=False); n += len(d); print(f"{'17_validation_slip_detector':42s}{len(d):9,d} layouts")
    d = read("step8/runs/*.csv"); d["position_error"] = d.p; n += save(d, "18_position_error", "frozen, " + d.arm.map(LAYER), ["position_error", "path_m", "final_dist_m", "believed_step", "believed_true_dist_m"])
    print(f"{'total':42s}{n:9,d}")


if __name__ == "__main__":
    main()
