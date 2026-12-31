"""Step 6 - hypotheses H14-H16 and repeats of H9 and H10 on new layouts (see step6/DESIGN.md). Written before the runs finished."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
from navsim import TEST_FAMILIES
import step3_analysis as A3

OUT, SEEDS = "step6", list(range(10))
BASE, SENS, LATE = set(range(8500, 8700)), set(range(8500, 8550)), set(range(8500, 9000))
CONDS = ["small", "large", "noisy", "delay100", "delay200", "heavy", "weak"]
LAB = {"nominal_none": "frozen", "nominal_planner": "frozen + layer", "nominal_stopturn30": "frozen + stop-and-turn, narrow view", "nominal_stopturn60": "frozen + stop-and-turn, wide view"}


def load():
    fr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/runs/[brs]*_*.csv"))], ignore_index=True)
    fr["arm"] = fr.cond + "_" + fr.layer.fillna("none") + fr.angle.map(lambda a: "" if pd.isna(a) else str(int(a)))
    le = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/runs/learn_*.csv"))], ignore_index=True)
    return fr, le


def share(d, arm, layouts, out, by=("family", "seed")):
    x = d[(d.arm == arm) & d.layout_seed.isin(layouts)]
    return x.outcome.eq(out).groupby([x[c] for c in by]).mean() * 100


def tost(dif, m=5):
    se, t = dif.std(ddof=1) / np.sqrt(len(dif)), stats.t(len(dif) - 1)
    p = max(t.sf((dif.mean() + m) / se), t.cdf((dif.mean() - m) / se)) if se > 0 else float(abs(dif.mean()) >= m)
    return {"ci90_low": dif.mean() - t.ppf(.95) * se, "ci90_high": dif.mean() + t.ppf(.95) * se, "p_tost": p}


def hypotheses(fr, le):
    C2 = ["corridor", "deadend"]
    allf = pd.concat([fr, le], ignore_index=True)
    spec = [("H15", "planner layer - stop-and-turn (narrow view)", "nominal_planner", "nominal_stopturn30", BASE, TEST_FAMILIES, True),
            ("H15b", "planner layer - stop-and-turn (wide view)", "nominal_planner", "nominal_stopturn60", BASE, TEST_FAMILIES, True),
            ("H9r", "frozen + layer - frozen", "nominal_planner", "nominal_none", BASE, TEST_FAMILIES, False),
            ("H14", "learning without penalty - with penalty", "learn_nopenalty", "learn_penalty", LATE, C2, True),
            ("H10r", "learning with penalty - frozen, both + layer", "learn_penalty", "nominal_planner", LATE, C2, True),
            ("H10n", "learning without penalty - frozen, both + layer", "learn_nopenalty", "nominal_planner", LATE, C2, True)]
    rows = []
    for h, what, a, b, lay, fams, eq in spec:
        for out in ("success", "collision"):
            A, B = share(allf, a, lay, out), share(allf, b, lay, out)
            for f in fams:
                x, y = A.loc[f].loc[SEEDS].values, B.loc[f].loc[SEEDS].values
                rows.append({"hypothesis": h, "comparison": what, "outcome": out, "group": f, "mean_a": x.mean(), "mean_b": y.mean(), "mean_diff": (x - y).mean(),
                             **A3.paired_test(x, y), **(tost(x - y) if eq and out == "success" else {})})
    for c in CONDS:
        for out in ("success", "collision"):
            m = {l: share(fr, f"{c}_{l}", SENS, out).unstack("family").mean(axis=1).loc[SEEDS].values for l in ("planner", "none")}
            x, y = m["planner"], m["none"]
            rows.append({"hypothesis": "H16", "comparison": "frozen + layer - frozen, changed robot, mean of 6 families", "outcome": out, "group": c, "mean_a": x.mean(), "mean_b": y.mean(),
                         "mean_diff": (x - y).mean(), **A3.paired_test(x, y)})
    T = pd.DataFrame(rows)
    T["p_holm"] = T.groupby("hypothesis").p.transform(lambda p: A3.holm(p.values))
    T["significant_0.05"] = T.p_holm < .05
    q = T.p_tost.notna()
    T.loc[q, "p_tost_holm"] = T[q].groupby("hypothesis").p_tost.transform(lambda p: A3.holm(p.values))
    T["equivalent_within_5_points"] = np.where(q, T.p_tost_holm < .05, None)
    return T


def outcomes(d, arms, layouts):
    x = d[d.arm.isin(arms) & d.layout_seed.isin(layouts)]
    t = x.groupby(["family", "arm"]).outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=["success", "collision", "timeout"], fill_value=0).mul(100)
    g = x.groupby(["family", "arm"])
    t["n_runs"], t["planner_or_rule_drives_pct"] = g.size(), 100 * g.fallback_steps.sum() / g.steps.sum()
    return t


def checks(fr, le):
    c = {}
    n = fr.groupby(["set", "arm", "family", "seed"]).size()
    c["ok_base_runs"] = len(n.loc["base"]) == 240 and bool((n.loc["base"] == 200).all())
    c["ok_sens_runs"] = len(n.loc["sens"]) == 840 and bool((n.loc["sens"] == 50).all())
    c["ok_rest_runs"] = len(n.loc["rest"]) == 20 and bool((n.loc["rest"] == 300).all())
    g = le.groupby(["arm", "family", "seed"])
    c["ok_learning_runs_and_order"] = len(g) == 40 and all(x.sort_values("episode").layout_seed.tolist() == list(range(8000, 9000)) for _, x in g)
    c["ok_no_duplicates"] = not fr.duplicated(["arm", "family", "seed", "layout_seed"]).any() and not le.duplicated(["arm", "family", "seed", "layout_seed"]).any()
    c["ok_no_takeover_without_layer"] = bool((fr[fr.layer.fillna("none") == "none"].fallback_steps == 0).all())
    m = [json.load(open(f)) for f in glob.glob(f"{OUT}/runs/learn_*.json")]
    w = [x["weight_change_l2"] for x in m]
    c["ok_weights"] = len(m) == 40 and not any(x["any_nan_weight"] for x in m) and min(w) > 0
    c["weight_change_l2_range"] = [min(w), max(w)]
    c["ok_outcomes"] = set(fr.outcome) | set(le.outcome) <= {"success", "collision", "timeout"}
    c["n_frozen_runs"], c["n_learning_runs"] = len(fr), len(le)
    return c


def informed(fr):
    """Exploratory: the planner that knows the delay or the true braking, on Test B's layouts."""
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/runs/informed_*.csv"))], ignore_index=True)
    d["arm"] = d.cond + "_informed"
    n = d.groupby(["arm", "family", "seed"]).size()
    assert len(n) == 180 and (n == 50).all()
    al, rows = pd.concat([fr, d], ignore_index=True), []
    for c in ("delay100", "delay200", "weak"):
        for ref in ("none", "planner"):
            for out in ("success", "collision"):
                x, y = (share(al, f"{c}_{l}", SENS, out).unstack("family").mean(axis=1).loc[SEEDS].values for l in ("informed", ref))
                rows.append({"cond": c, "comparison": f"informed layer - {'policy alone' if ref == 'none' else 'uninformed layer'}", "outcome": out, "mean_informed": x.mean(), "mean_reference": y.mean(),
                             "mean_diff": (x - y).mean(), **A3.paired_test(x, y)})
    T = pd.DataFrame(rows)
    T["p_holm"] = A3.holm(T.p.values)
    return d, T, outcomes(al, [f"{c}_{l}" for c in ("delay100", "delay200", "weak") for l in ("none", "planner", "informed")], SENS)


if __name__ == "__main__":
    fr, le = load()
    c = checks(fr, le)
    assert all(v for k, v in c.items() if k.startswith("ok_")), c
    T = hypotheses(fr, le)
    T.to_csv(f"{OUT}/hypotheses.csv", index=False)
    fr.to_csv(f"{OUT}/frozen_episodes.csv", index=False)
    le.to_csv(f"{OUT}/learning_episodes.csv", index=False)
    b = outcomes(fr, list(LAB), BASE)
    b.reset_index().to_csv(f"{OUT}/outcomes_simple_rule.csv", index=False)
    al = pd.concat([fr, le], ignore_index=True)
    p = outcomes(al, ["nominal_planner", "learn_penalty", "learn_nopenalty"], LATE).loc[["corridor", "deadend"]]
    p.reset_index().to_csv(f"{OUT}/outcomes_penalty.csv", index=False)
    s = outcomes(fr, [f"{k}_{l}" for k in ["nominal", *CONDS] for l in ("none", "planner")], SENS)
    s.reset_index().to_csv(f"{OUT}/outcomes_changed_robots.csv", index=False)
    di, Ti, oi = informed(fr)
    di.to_csv(f"{OUT}/informed_episodes.csv", index=False); Ti.to_csv(f"{OUT}/informed_tests_exploratory.csv", index=False); oi.reset_index().to_csv(f"{OUT}/outcomes_informed.csv", index=False)
    r = json.load(open(f"{OUT}/registry.json")); r["run_checks"] = c; json.dump(r, open(f"{OUT}/registry.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(c); print(b.round(1).to_string()); print(p.round(1).to_string()); print(s.success.unstack("arm").round(1).to_string()); print(s.collision.unstack("arm").round(1).to_string())
    print(oi.success.unstack("arm").round(1).to_string()); print(oi.collision.unstack("arm").round(1).to_string()); print(Ti.drop(columns=["statistic", "n_nonzero", "median_diff"]).round(4).to_string())
    print(T.drop(columns=["comparison", "statistic", "n_nonzero", "median_diff"]).round(4).to_string())
