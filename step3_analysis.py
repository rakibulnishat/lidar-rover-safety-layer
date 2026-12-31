"""Step 3 - re-test of adapted policies, break-even crash counts and hypothesis tests.

Hypotheses (fixed before any test was run), per unseen family, paired over the 10 pre-training seeds:
  H1  online learning raises post-adaptation success over frozen          (online vs frozen, family test layouts)
  H2  online learning crashes more than frozen during the stream           (online vs frozen, stream crashes)
  H3a the fallback cuts stream crashes against plain online learning       (fallback vs online, stream crashes)
  H3b ... without lowering post-adaptation success                         (fallback vs online, family test layouts)
  H4  replay reduces forgetting against plain online learning              (replay vs online, drop on sparse+dense)
Test: two-sided Wilcoxon signed-rank (scipy, zero_method='wilcox'), effect = median paired difference and
matched-pairs rank-biserial r. Multiple comparisons: Holm within each hypothesis across its 6 families
(changed from Holm across all 30 tests before any test was run: with 10 seeds the smallest two-sided p, 2/1024,
is above 0.05/30, so no test could have passed).
A non-significant H3b difference is not evidence of no loss; no equivalence margin was fixed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from navsim import TEST_FAMILIES

OUT = "step3"
WINDOW = 50


def retest_job(args):
    """Pool worker: (family, arm, seed) -> adapted policy, deterministic, on its family's 50 test layouts and on
    the 100 sparse/dense test layouts (forgetting)."""
    import torch
    torch.set_num_threads(1)
    import step2_ppo as P2
    family, arm, seed = args
    path = os.path.join(OUT, "models", f"{family}_{arm}_s{seed}.zip")
    df = P2.evaluate(path, families=(family, "sparse", "dense"), tag=f"{family}_{arm}_s{seed}")
    df["adapted_on"], df["arm"], df["seed"] = family, arm, seed
    return df


def retest_file_job(args):
    """Resumable wrapper: writes step3/retest/<family>_<arm>_s<seed>.csv; skips it if present."""
    family, arm, seed = args
    out = os.path.join(OUT, "retest", f"{family}_{arm}_s{seed}.csv")
    if os.path.exists(out):
        return args, "skipped"
    try:
        df = retest_job(args)
        tmp = out + ".tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, out)
        return args, len(df)
    except Exception as e:  # report, do not kill the pool
        return args, f"ERROR {type(e).__name__}: {e}"


def load_streams():
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "runs", "*.csv"))], ignore_index=True)
    df["crash"] = df.outcome.eq("collision")
    df["succ"] = df.outcome.eq("success")
    return df


def break_even(streams):
    """Crashes a learning arm paid before its 50-episode moving success first stays above the reference
    (frozen PPO of the same seed, or DWA) for the rest of the stream. NaN = never."""
    rows = []
    dwa = {f: g.sort_values("episode") for f, g in streams[streams.arm == "dwa"].groupby("family")}
    for (fam, arm, seed), g in streams[streams.arm.isin(["online", "replay", "fallback"])].groupby(["family", "arm", "seed"]):
        g = g.sort_values("episode")
        ma = g.succ.rolling(WINDOW).mean().values
        for ref_name, ref in (("frozen", streams[(streams.family == fam) & (streams.arm == "frozen") & (streams.seed == seed)].sort_values("episode")),
                              ("dwa", dwa[fam])):
            rma = ref.succ.rolling(WINDOW).mean().values
            above = ma > rma
            idx = np.nan
            for e in range(WINDOW - 1, len(above)):
                if above[e:].all():
                    idx = e
                    break
            crashes = int(g.crash.values[: idx + 1].sum()) if not np.isnan(idx) else np.nan
            rows.append({"family": fam, "arm": arm, "seed": seed, "reference": ref_name, "break_even_episode": idx,
                         "crashes_paid": crashes, "total_stream_crashes": int(g.crash.sum())})
    return pd.DataFrame(rows)


def run_checks(streams, registry):
    """Checks from the plan. Returns a dict of check -> value; every 'ok_' entry must be True."""
    from navsim import TEST_FAMILIES as FAMS
    c = {}
    keys = streams.groupby(["family", "arm", "seed"])
    c["n_streams"] = int(keys.ngroups)
    c["ok_n_streams"] = keys.ngroups == len(FAMS) * (10 * 4 + 1)
    c["ok_300_episodes_each"] = bool((keys.size() == 300).all())
    want = list(range(2000, 2300))
    c["ok_same_layout_order_every_stream"] = all(g.sort_values("episode").layout_seed.tolist() == want for _, g in keys)
    fb = streams[streams.fallback_steps > 0].arm.unique().tolist()
    c["arms_with_fallback_steps"] = fb
    c["ok_fallback_only_in_fallback_arm"] = fb == ["fallback"]
    f = streams[streams.arm == "fallback"]
    c["fallback_share_of_steps_by_family"] = {k: round(float(v), 3) for k, v in
                                              (f.groupby("family").fallback_steps.sum() / f.groupby("family").steps.sum()).items()}
    pilot = registry.get("pilot", {}).get("crashes_logged", {})
    tot = streams.groupby(["family", "arm", "seed"]).crash.sum()
    c["ok_pilot_crash_totals_reproduced_from_logs"] = all(int(tot.loc[(k.split("/")[0], k.split("/")[1], int(k.split("/")[2]))]) == v
                                                         for k, v in pilot.items())
    runs = {k: v for k, v in registry.items() if k.startswith("run_")}
    c["n_learning_runs_in_registry"] = len(runs)
    c["ok_learning_runs_180"] = len(runs) == 180
    c["ok_registry_episodes_300"] = all(v.get("episodes") == 300 for v in runs.values())
    c["ok_no_nan_weights"] = not any(v.get("any_nan_weight") for v in runs.values())
    w = [v["weight_change_l2"] for v in runs.values()]
    c["weight_change_l2_min_max"] = [round(min(w), 3), round(max(w), 3)]
    c["ok_weights_changed"] = min(w) > 0
    return c


def paired_test(x, y):
    """Two-sided Wilcoxon signed-rank on paired arrays x - y (10 seeds)."""
    # round after subtracting: floating-point noise otherwise breaks ties and gives false zero/non-zero differences (fixed 2026-12-30)
    d = np.round(np.asarray(x, float) - np.asarray(y, float), 6)
    nz = d[d != 0]
    if len(nz) == 0:
        return {"statistic": np.nan, "p": 1.0, "n_nonzero": 0, "median_diff": 0.0, "rank_biserial": 0.0}
    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    ranks = pd.Series(np.abs(nz)).rank().values
    wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    return {"statistic": float(res.statistic), "p": float(res.pvalue), "n_nonzero": int(len(nz)),
            "median_diff": float(np.median(d)), "rank_biserial": float((wp - wm) / (wp + wm))}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj


def hypothesis_table(streams, retest, frozen_eval):
    """frozen_eval: step2/frozen_eval.csv (frozen PPO on the same family test layouts and on sparse/dense)."""
    crashes = streams.groupby(["family", "arm", "seed"]).crash.sum()
    fam_succ = retest[retest.family == retest.adapted_on].groupby(["adapted_on", "arm", "seed"]).outcome.apply(lambda x: (x == "success").mean())
    fz = frozen_eval.assign(s=frozen_eval.outcome.eq("success"))
    frozen_fam = fz.groupby(["family", "seed"]).s.mean()
    frozen_train = fz[fz.family.isin(["sparse", "dense"])].groupby("seed").s.mean()
    train_succ = retest[retest.family.isin(["sparse", "dense"])].groupby(["adapted_on", "arm", "seed"]).outcome.apply(lambda x: (x == "success").mean())
    forgetting = {k: frozen_train.loc[k[2]] - v for k, v in train_succ.items()}          # drop in sparse+dense success
    seeds = list(range(10))
    rows = []
    for fam in TEST_FAMILIES:
        defs = {
            "H1": ("post-adaptation success, online - frozen", [fam_succ.loc[(fam, "online", s)] for s in seeds], [frozen_fam.loc[(fam, s)] for s in seeds]),
            "H2": ("stream crashes, online - frozen", [crashes.loc[(fam, "online", s)] for s in seeds], [crashes.loc[(fam, "frozen", s)] for s in seeds]),
            "H3a": ("stream crashes, fallback - online", [crashes.loc[(fam, "fallback", s)] for s in seeds], [crashes.loc[(fam, "online", s)] for s in seeds]),
            "H3b": ("post-adaptation success, fallback - online", [fam_succ.loc[(fam, "fallback", s)] for s in seeds], [fam_succ.loc[(fam, "online", s)] for s in seeds]),
            "H4": ("forgetting (drop in sparse+dense success), replay - online", [forgetting[(fam, "replay", s)] for s in seeds], [forgetting[(fam, "online", s)] for s in seeds]),
        }
        for h, (what, x, y) in defs.items():
            r = paired_test(x, y)
            rows.append({"hypothesis": h, "family": fam, "comparison": what, "mean_a": float(np.mean(x)), "mean_b": float(np.mean(y)), **r})
    t = pd.DataFrame(rows)
    t["p_holm_within_hypothesis"] = t.groupby("hypothesis").p.transform(lambda p: holm(p.values))
    t["significant_0.05"] = t.p_holm_within_hypothesis < 0.05
    return t
