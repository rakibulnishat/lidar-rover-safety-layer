"""Repeat an experiment of the study in full, or a small part of it, and compare every run with the stored result.

    python run_experiment.py list                          show all experiments, their size and the time they take
    python run_experiment.py position --only 4             the first 4 jobs of the position-error test
    python run_experiment.py position --only 4 --random    4 jobs picked at random
    python run_experiment.py position --processes 8        the whole test on 8 processor cores

Nothing in the repository is overwritten: the work is done in the folder rerun/, which can be deleted afterwards. A finished
job is skipped, so an interrupted experiment continues where it stopped. One job is one policy in one environment.
Run python unpack_results.py first."""
import argparse, glob, importlib, os, random, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
FAM = ["clutter", "corridor", "deadend", "moving", "slip", "low"]
P = range(10)
CD = ("corridor", "deadend")
# name: (what it is, section of the paper, rough number of processor-core hours)
INFO = {
    "training": ("Pre-train the ten policies, 2 million steps each", "4.1", 5),
    "tuning": ("Tune the planner (720 runs) and test it alone (400 runs)", "3.6, 4.1", .2),
    "earlier": ("Earlier experiment, 300 layouts per environment", "3.11", 6),
    "earlier-after": ("Earlier experiment, policies after learning (needs earlier)", "3.11", .5),
    "learning-rate": ("Choice of the learning rate for learning on the job", "3.5", 1),
    "without-layer": ("1,000 layouts: frozen, learning, learning with replay, planner alone; no layer", "4.2", 6),
    "without-layer-after": ("Policies after learning without the layer, on other layouts", "4.2", .5),
    "first-layer": ("First version of the new layer", "3.11", 6),
    "first-layer-after": ("The same policies after learning (needs first-layer)", "3.11", .5),
    "layer": ("Frozen policies with the safety layer and with each part of it", "4.3, 4.6", 6),
    "layer-learning": ("1,000 layouts: learning with the safety layer", "4.4", 10),
    "final-test": ("Policies after learning and frozen ones, with the layer, 100 new layouts", "4.5", 2),
    "rule-tuning": ("Choice of the front sector of the stop-and-turn rule", "3.8", .2),
    "rule": ("Safety layer against the stop-and-turn rule, 200 new layouts", "4.7", 2),
    "robots": ("Eight robots: size, noise, weight, delay, braking", "4.8", 3),
    "informed": ("Planner that knows the delay or the braking", "4.8", 1),
    "penalty": ("Learning with and without the takeover penalty, 1,000 new layouts", "4.10", 8),
    "stopping": ("Stopping-condition test", "4.9", 2),
    "position": ("Position-error test", "4.11", 2),
}


def jobs(name):
    """List of (module, function, argument, result file)."""
    s3 = lambda k, f, a, s: ("step3_online", "job", (k, f, a, s), f"step3/runs/{f}_{a}_s{'x' if s is None else s}.csv")
    s4 = lambda t, f, a, s, learn=False: ("step4", "job", ("learn", t, f, a, s, 1e-4) if learn else ("fixed", t, f, a, s), f"step4/runs/{t}_{f}_{a}_s{'x' if s is None else s}.csv")
    s5 = lambda w, f, k, s, n: ("step5", "job", (w, f, k, s, n), f"step5/runs/{f}_{ {'frozen': 'frozen', 'dwa': 'dwa', 'learn': 'online'}[w] }_{k}_s{'x' if s is None else s}.csv")
    if name == "training":
        return [("run_experiment", "train", s, f"step2/train_episodes_s{s}.csv") for s in P]
    if name == "tuning":
        return [("run_experiment", "tune", None, "step1/dwa_tuning.csv"), ("run_experiment", "tune", None, "step1/dwa_eval.csv")]
    if name == "earlier":
        return [s3("fixed", f, "dwa", None) for f in FAM] + [s3("fixed" if a == "frozen" else "learn", f, a, s) for s in P for f in FAM for a in ("frozen", "online", "replay", "fallback")]
    if name == "earlier-after":
        return [("step3_analysis", "retest_file_job", (f, a, s), f"step3/retest/{f}_{a}_s{s}.csv") for s in P for f in FAM for a in ("online", "replay", "fallback")]
    if name == "learning-rate":
        return [("step4", "job", ("learn", "lrcheck", f, "online", s, lr), f"step4/runs/lr{lr:g}_{f}_online_s{s}.csv") for s in (0, 1) for f in FAM for lr in (1e-4, 3e-4, 1e-3)]
    if name == "without-layer":
        return [s4("long", f, "dwa", None) for f in FAM] + [s4("long", f, a, s, a != "frozen") for s in P for f in FAM for a in ("frozen", "online", "replay")]
    if name == "without-layer-after":
        return [("step4_analysis", "retest_file_job", (t, f, a, s), f"step4/retest/{t}_{f}_{a}_s{s}.csv") for s in P for f in FAM for t, a in (("long", "online"), ("long", "replay"))]
    if name == "first-layer-after":
        return [("step4_analysis", "retest_file_job", ("v2", f, "fallback2", s), f"step4/retest/v2_{f}_fallback2_s{s}.csv") for s in P for f in FAM]
    if name == "first-layer":
        return [s4("v2", f, "dwa2", None) for f in FAM] + [s4("v2", f, "fallback2", s, True) for s in P for f in FAM]
    if name == "layer":
        return [s5("dwa", f, "v2", None, "split") for f in FAM] + [s5("frozen", f, k, s, "split" if k == "v2" else "part") for s in P for f in FAM for k in ("v2", "v1", "ring", "slip")]
    if name == "layer-learning":
        return [s5("learn", f, "v2", s, "long") for s in P for f in FAM]
    if name == "final-test":
        return [("step5", "job", ("retest", f, k, s, None), f"step5/retest/{f}_{k}_s{s}.csv") for s in P for f in FAM for k in ("frozen", "online", "online_v2")]
    if name in ("rule-tuning", "rule", "robots", "penalty"):
        import step6
        out = []
        for a in step6.jobs({"rule-tuning": "tune", "rule": "base", "robots": "sens", "penalty": "learn"}[name]):
            if a["kind"] == "frozen":
                out.append(("step6", "job", a, f"step6/runs/{a['set']}_{a['cond']}_{a['layer']}{a.get('angle', '')}_{a['family']}_s{a['seed']}.csv"))
            else:
                out.append(("step6", "job", a, f"step6/runs/learn_{'' if a['penalty'] else 'no'}penalty_{a['family']}_s{a['seed']}.csv"))
        return out
    if name == "informed":
        return [("step6_extra", "job", (c, f, s), f"step6/runs/informed_{c}_{f}_s{s}.csv") for s in P for c in ("delay100", "delay200", "weak") for f in FAM]
    if name == "stopping":
        import step7
        return [("step7", "job", (c, a, f, s), f"step7/runs/{c}_{a}_{f}_s{s}.csv") for s in P for c, a in step7.ARMS for f in FAM]
    import step8
    return [("step8", "job", (p, a, f, s), f"step8/runs/p{round(p * 100):02d}_{a}_{f}_s{s}.csv") for s in P for p, a in step8.ARMS for f in FAM]


def train(seed):
    import step2_ppo as S2
    if seed < 2:                                       # the study trained policies 0 and 1 to 1 million steps first, then went on
        S2.train_seed(seed, 1_000_000)
    return seed, S2.train_seed(seed, 2_000_000)


def tune(_):
    import step1_dwa as S1
    return None, len(S1.evaluate(S1.tune()[1]))


def work(j):
    module, function, arg, path = j; t = time.time()
    try:
        r = getattr(importlib.import_module(module), function)(arg)[1]
    except Exception as e:
        r = f"ERROR {type(e).__name__}: {e}"
    if isinstance(r, str) and r.startswith("ERROR"):
        return path, r, None, time.time() - t
    return path, "", compare(path), time.time() - t


def compare(path):
    """(runs with the same outcome and length, runs compared, difference in the share of goals reached, in points)"""
    import pandas as pd
    new, ref = pd.read_csv(path), os.path.join(HERE, path)
    if path.startswith("step2/"):
        old = pd.read_csv(os.path.join(HERE, "step2/train_episodes.csv")); old = old[old.seed == int(path[:-4].rsplit("s", 1)[1])].reset_index(drop=True)
        k = min(len(old), len(new)); a, b = new.iloc[:k], old.iloc[:k]
        same = (a.layout_seed.values == b.layout_seed.values) & (a.outcome.values == b.outcome.values) & (a.steps.values == b.steps.values)
    else:
        key = [c for c in ("family", "layout_seed", "p_safety_margin", "p_w_clear", "p_w_heading", "p_horizon") if c in new]
        m = new.merge(pd.read_csv(ref), on=key, suffixes=("", "_old")); a, b = m, m.rename(columns={"outcome": "x", "outcome_old": "outcome"})
        same = (m.outcome == m.outcome_old) & (m.steps == m.steps_old)
    ok = lambda d: 100 * d.outcome.eq("success").mean()
    return int(same.sum()), len(same), ok(a) - ok(b)


def prepare(dst):
    """A work folder with the code, the pre-trained policies and the chosen settings, but no results."""
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.c")):
        shutil.copy2(f, dst)
    shutil.copytree(os.path.join(HERE, "navsim"), os.path.join(dst, "navsim"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    for k in range(1, 9):
        for sub in ("runs", "retest", "models"):
            os.makedirs(os.path.join(dst, f"step{k}", sub), exist_ok=True)
        r = os.path.join(HERE, f"step{k}", "registry.json")
        if os.path.exists(r) and not os.path.exists(os.path.join(dst, f"step{k}", "registry.json")):
            shutil.copy2(r, os.path.join(dst, f"step{k}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["list", *INFO]); ap.add_argument("--only", type=int); ap.add_argument("--random", action="store_true")
    ap.add_argument("--processes", type=int, default=2); a = ap.parse_args()
    if a.experiment == "list":
        print(f"{'name':21s}{'core hours':>11s}  {'section':10s} what it is")
        for k, (what, sec, h) in INFO.items():
            print(f"{k:21s}{'under 1' if h < 1 else 'about ' + str(h):>11s}  {sec:10s} {what}")
        return
    if a.experiment != "training" and not os.path.exists(os.path.join(HERE, "step8/runs")):
        raise SystemExit("Run python unpack_results.py first.")
    dst = os.path.join(HERE, "rerun"); prepare(dst)
    os.chdir(dst); sys.path.insert(0, dst); os.environ["PYTHONPATH"] = dst
    if a.experiment != "training":                      # all other experiments start from the study's own ten policies
        for f in glob.glob(os.path.join(HERE, "step2/ppo_seed*_2000k.zip")):
            shutil.copy2(f, "step2")
    else:
        for f in glob.glob("step2/ppo_seed*_2000k.zip"):
            if not os.path.exists(f"step2/train_episodes_s{f.split('seed')[1].split('_')[0]}.csv"):
                os.remove(f)
    J = jobs(a.experiment)
    if a.random:
        random.shuffle(J)
    J = J[:a.only] if a.only else J
    need = {"without-layer-after": ("step4/models/{}.zip", lambda p: os.path.basename(p)[:-4]), "earlier-after": ("step3/models/{}.zip", lambda p: os.path.basename(p)[:-4])}
    need["first-layer-after"] = need["without-layer-after"]
    if a.experiment in ("without-layer-after", "final-test", "earlier-after", "first-layer-after"):
        files = [need[a.experiment][0].format(need[a.experiment][1](j[3])) for j in J] if a.experiment in need else \
            [f"step4/models/long_{j[2][1]}_online_s{j[2][3]}.zip" if j[2][2] == "online" else f"step5/models/{j[2][1]}_online_v2_s{j[2][3]}.zip" for j in J if j[2][2] != "frozen"]
        for f in files:
            if not os.path.exists(f) and os.path.exists(os.path.join(HERE, f)):
                shutil.copy2(os.path.join(HERE, f), f)
        lost = [f for f in files if not os.path.exists(f)]
        if lost:
            raise SystemExit(f"{len(lost)} policies after learning are missing, for example {lost[0]}.\nPolicies of Steps 4 and 5 are on the release page (see README.md). The others are made by the learning experiment itself.")
    if any("replay" in str(j[2]) for j in J if j[1] == "job"):
        import step3_online, torch
        torch.set_num_threads(1); print("Collecting 50,000 states for the replay arm (once) ...", flush=True)
        step3_online.replay_states()
    import step5; step5._lib()                                 # compile once, before the workers start
    import multiprocessing as mp
    print(f"{a.experiment}: {len(J)} jobs on {a.processes} processes, results in rerun/", flush=True); t, S, N, bad = time.time(), 0, 0, 0
    with mp.get_context("spawn").Pool(a.processes) as pool:
        for i, (path, err, c, w) in enumerate(map(work, J) if a.experiment == "tuning" else pool.imap_unordered(work, J)):   # tuning starts its own workers
            if err:
                bad += 1; print(f"{i + 1}/{len(J)} {path}: {err}", flush=True); continue
            S, N = S + c[0], N + c[1]
            print(f"{i + 1}/{len(J)} {path}: {c[0]} of {c[1]} runs identical; goals reached {c[2]:+.1f} points against the study ({w:.0f} s)", flush=True)
    print(f"\n{S} of {N} runs identical to the stored results, {bad} errors, {(time.time() - t) / 60:.1f} minutes.")
    if S < N:
        print("Runs can differ on another processor or with other library versions. Then compare the shares, not single runs.")


if __name__ == "__main__":
    main()
