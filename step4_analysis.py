"""Step 4 - re-test, checks, hypotheses H5-H8 and break-even counts.

Hypotheses (fixed in the approved plan before any Step 4 run), per unseen family, paired over the 10 seeds,
two-sided Wilcoxon signed-rank, Holm within each hypothesis over its 6 families (the correction chosen for Step 3):
  H5  online - frozen: crashes over layouts 501-1000 of the 1000-layout stream
  H6  online - frozen: success after adaptation on the family's 50 test layouts (frozen = Step 2 evaluation)
  H7  replay - online: forgetting (drop in sparse+dense success against the same seed's pre-trained policy)
  H8  fallback2 (safety layer v2) - Step 3 fallback: crashes over Step 3's 300-layout stream
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glob, os
import numpy as np
import pandas as pd
from navsim import TEST_FAMILIES
import step3_analysis as A3

OUT = "step4"


def retest_file_job(args):
    """(tag, family, arm, seed) -> step4/retest/<tag>_<family>_<arm>_s<seed>.csv; skipped if present."""
    tag, family, arm, seed = args
    out = os.path.join(OUT, "retest", f"{tag}_{family}_{arm}_s{seed}.csv")
    if os.path.exists(out):
        return args, "skipped"
    try:
        import torch
        torch.set_num_threads(1)
        import step2_ppo as P2
        df = P2.evaluate(os.path.join(OUT, "models", f"{tag}_{family}_{arm}_s{seed}.zip"),
                         families=(family, "sparse", "dense"), tag=f"{tag}_{family}_{arm}_s{seed}")
        df["experiment"], df["adapted_on"], df["arm"], df["seed"] = tag, family, arm, seed
        df.to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        return args, len(df)
    except Exception as e:
        return args, f"ERROR {type(e).__name__}: {e}"


def load_streams():
    rows = []
    for f in glob.glob(os.path.join(OUT, "runs", "*.csv")):
        name = os.path.basename(f)
        if name.startswith("lr"):
            continue
        d = pd.read_csv(f)
        d["experiment"] = name.split("_")[0]
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    df["crash"] = df.outcome.eq("collision")
    df["succ"] = df.outcome.eq("success")
    return df


def succ(df, keys):
    return df.assign(s=df.outcome.eq("success")).groupby(keys).s.mean()


def hypothesis_table(st, rt, frozen_eval, step3_streams):
    seeds = list(range(10))
    long = st[st.experiment == "long"]
    late = long[long.episode >= 500].groupby(["family", "arm", "seed"]).crash.sum()
    rt_long = rt[rt.experiment == "long"]
    own = succ(rt_long[rt_long.family == rt_long.adapted_on], ["adapted_on", "arm", "seed"])
    fam_fz = succ(frozen_eval, ["family", "seed"])
    trn = succ(rt_long[rt_long.family.isin(["sparse", "dense"])], ["adapted_on", "arm", "seed"])
    trn_fz = succ(frozen_eval[frozen_eval.family.isin(["sparse", "dense"])], ["seed"])
    v2 = st[st.experiment == "v2"].groupby(["family", "arm", "seed"]).crash.sum()
    s3 = step3_streams.assign(crash=step3_streams.outcome.eq("collision")).groupby(["family", "arm", "seed"]).crash.sum()
    rows = []
    for fam in TEST_FAMILIES:
        defs = {
            "H5": ("crashes over layouts 501-1000, online - frozen", [late.loc[(fam, "online", s)] for s in seeds], [late.loc[(fam, "frozen", s)] for s in seeds]),
            "H6": ("success after adaptation, online - frozen", [own.loc[(fam, "online", s)] for s in seeds], [fam_fz.loc[(fam, s)] for s in seeds]),
            "H7": ("forgetting (drop in sparse+dense success), replay - online",
                   [trn_fz.loc[s] - trn.loc[(fam, "replay", s)] for s in seeds], [trn_fz.loc[s] - trn.loc[(fam, "online", s)] for s in seeds]),
            "H8": ("crashes over Step 3's 300 layouts, safety layer v2 - Step 3 fallback", [v2.loc[(fam, "fallback2", s)] for s in seeds], [s3.loc[(fam, "fallback", s)] for s in seeds]),
        }
        for h, (what, x, y) in defs.items():
            rows.append({"hypothesis": h, "family": fam, "comparison": what, "mean_a": float(np.mean(x)), "mean_b": float(np.mean(y)), **A3.paired_test(x, y)})
    t = pd.DataFrame(rows)
    t["p_holm_within_hypothesis"] = t.groupby("hypothesis").p.transform(lambda p: A3.holm(p.values))
    t["significant_0.05"] = t.p_holm_within_hypothesis < 0.05
    return t


def run_checks(st, reg):
    c = {}
    long, v2 = st[st.experiment == "long"], st[st.experiment == "v2"]
    gl, gv = long.groupby(["family", "arm", "seed"]), v2.groupby(["family", "arm", "seed"])
    c["n_long_streams"], c["n_v2_streams"] = gl.ngroups, gv.ngroups
    c["ok_counts"] = gl.ngroups == 6 * (10 * 3 + 1) and gv.ngroups == 6 * (10 + 1)
    c["ok_long_1000_in_order"] = all(g.sort_values("episode").layout_seed.tolist() == list(range(6000, 7000)) for _, g in gl)
    c["ok_v2_300_in_order"] = all(g.sort_values("episode").layout_seed.tolist() == list(range(2000, 2300)) for _, g in gv)
    c["arms_with_fallback_steps"] = sorted(st[st.fallback_steps > 0].arm.unique().tolist())
    c["ok_safety_layer_only_in_v2_arms"] = set(c["arms_with_fallback_steps"]) <= {"fallback2"} and \
        set(st[st.cautious.astype(bool)].arm.unique()) <= {"fallback2", "dwa2"} and \
        set(st[st.ring_only_takeovers > 0].arm.unique()) <= {"fallback2"}
    runs = {k: v for k, v in reg.items() if k.startswith("run_long_") or k.startswith("run_v2_")}
    c["n_learning_runs"] = len(runs)
    c["ok_learning_runs_180"] = len(runs) == 180
    c["ok_no_nan"] = not any(v.get("any_nan_weight") for v in runs.values())
    w = [v["weight_change_l2"] for v in runs.values()]
    c["weight_change_l2_min_max"] = [round(min(w), 3), round(max(w), 3)]
    c["ok_weights_changed"] = min(w) > 0
    c["ok_outcomes_valid"] = bool(st.outcome.isin(["success", "collision", "timeout"]).all() and (st.steps <= 600).all()
                                  and (st[st.outcome == "timeout"].steps == 600).all())
    return c
