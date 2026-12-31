"""Step 5 - tables, checks and hypotheses H9-H13 (see step5/DESIGN.md, written before the runs)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glob, json, os
import numpy as np
import pandas as pd
from scipy import stats
from navsim import TEST_FAMILIES
import step3_analysis as A3

OUT = "step5"
SEEDS = list(range(10))
SPLIT = set(range(6000, 6150)) | set(range(6500, 7000))
LATE = set(range(6500, 7000))
PART = set(range(6000, 6150))


def load():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/runs/*.csv"))], ignore_index=True)
    o = pd.read_csv("step4/stream_episodes.csv", low_memory=False)
    o = o[(o.experiment == "long") & o.arm.isin(["frozen", "online", "dwa"])]
    r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/retest/*.csv"))], ignore_index=True)
    keep = ["family", "arm", "seed", "episode", "layout_seed", "outcome", "steps", "fallback_steps", "ring_only_takeovers", "cautious"]
    return pd.concat([d[keep], o[keep]], ignore_index=True), r[keep]


def share(d, arm, layouts, outcome):
    """(family, seed) -> share of layouts with this outcome."""
    x = d[(d.arm == arm) & (d.layout_seed.isin(layouts) if layouts is not None else True)]
    return x.outcome.eq(outcome).groupby([x.family, x.seed]).mean()


def hypotheses(d, r):
    spec = {"H9": ("frozen + v2 - frozen", d, "frozen_v2", "frozen", SPLIT),
            "H10": ("online + v2 - frozen + v2", d, "online_v2", "frozen_v2", LATE),
            "H11": ("adapted + v2 - frozen + v2, exploration off", r, "online_v2", "frozen", None),
            "H12": ("ring only - v1", d, "frozen_ring", "frozen_v1", PART),
            "H13": ("slip detector only - v1", d, "frozen_slip", "frozen_v1", PART)}
    rows, eq = [], []
    for h, (what, src, a, b, lay) in spec.items():
        for out in ("success", "collision"):
            A, B = share(src, a, lay, out) * 100, share(src, b, lay, out) * 100
            for f in TEST_FAMILIES:
                x, y = A.loc[f].loc[SEEDS].values, B.loc[f].loc[SEEDS].values
                rows.append({"hypothesis": h, "comparison": what, "outcome": out, "family": f, "mean_a": x.mean(), "mean_b": y.mean(),
                             "mean_diff": (x - y).mean(), **A3.paired_test(x, y)})
                if h in ("H10", "H11") and out == "success":
                    dif = x - y
                    se = dif.std(ddof=1) / np.sqrt(len(dif))
                    t = stats.t(len(dif) - 1)
                    p = max(t.sf((dif.mean() + 5) / se), t.cdf((dif.mean() - 5) / se)) if se > 0 else float(abs(dif.mean()) >= 5)
                    eq.append({"hypothesis": h, "family": f, "mean_diff": dif.mean(), "ci90_low": dif.mean() - t.ppf(.95) * se,
                               "ci90_high": dif.mean() + t.ppf(.95) * se, "p_tost": p})
    T = pd.DataFrame(rows)
    T["p_holm"] = T.groupby("hypothesis").p.transform(lambda p: A3.holm(p.values))
    T["significant_0.05"] = T.p_holm < 0.05
    E = pd.DataFrame(eq)
    E["p_tost_holm"] = E.groupby("hypothesis").p_tost.transform(lambda p: A3.holm(p.values))
    E["equivalent_within_5_points"] = E.p_tost_holm < 0.05
    return T, E


def outcome_table(d, arms, layouts):
    x = d[d.arm.isin(arms) & (d.layout_seed.isin(layouts) if layouts is not None else True)]
    p = x.groupby(["family", "arm"]).outcome.value_counts(normalize=True).unstack(fill_value=0).mul(100)
    for c in ("success", "collision", "timeout"):
        if c not in p:
            p[c] = 0.0
    return p[["success", "collision", "timeout"]]


def checks(d, r):
    c = {}
    n = d[~d.arm.isin(["frozen", "online", "dwa"])].groupby(["arm", "family", "seed"]).size()
    want = {"online_v2": (60, 1000), "frozen_v2": (60, 650), "dwa_v2": (6, 650), "frozen_v1": (60, 150), "frozen_ring": (60, 150), "frozen_slip": (60, 150)}
    c["ok_run_counts"] = all(len(n.loc[a]) == k and (n.loc[a] == m).all() for a, (k, m) in want.items())
    g = d[d.arm == "online_v2"].groupby(["family", "seed"])
    c["ok_online_order"] = all(x.sort_values("episode").layout_seed.tolist() == list(range(6000, 7000)) for _, x in g)
    c["ok_same_layouts"] = all(set(x.layout_seed) == SPLIT for _, x in d[d.arm.isin(["frozen_v2", "dwa_v2"])].groupby(["arm", "family", "seed"]))
    c["ok_ring_only_where_ring"] = d[d.ring_only_takeovers > 0].arm.isin(["online_v2", "frozen_v2", "frozen_ring"]).all()
    c["ok_slip_mode_only_where_detector"] = d[d.cautious.astype(bool)].arm.isin(["online_v2", "frozen_v2", "frozen_slip", "dwa_v2"]).all()
    q = r.groupby(["arm", "family", "seed"]).layout_seed.agg(lambda s: tuple(sorted(s)) == tuple(range(7000, 7100)))
    c["ok_retest"] = len(q) == 180 and bool(q.all())
    m = [json.load(open(f)) for f in glob.glob(f"{OUT}/runs/*online_v2*.json")]
    w = [x["weight_change_l2"] for x in m]
    c["ok_learning_runs"] = len(m) == 60 and not any(x["any_nan_weight"] for x in m) and min(w) > 0
    c["weight_change_l2_min_max"] = [min(w), max(w)]
    both = pd.concat([d, r])
    c["ok_outcomes"] = bool(both.outcome.isin(["success", "collision", "timeout"]).all() and (both[both.outcome == "timeout"].steps == 600).all())
    return {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in c.items()}
