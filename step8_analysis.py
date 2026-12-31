"""Step 8 analysis: the tests of step8/DESIGN.md. Written before any result was opened.   python step8_analysis.py"""
import glob, itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

FAM = ["clutter", "corridor", "deadend", "moving", "slip", "low"]
LEV = [0.0, 0.02, 0.05, 0.10]


def exact(d):
    d = np.round(np.asarray(d, float), 9); d = d[d != 0]
    if len(d) == 0:
        return 1.0
    r = rankdata(np.abs(d)); s = np.array(list(itertools.product([-1, 1], repeat=len(d)))) @ r
    return float((np.abs(s) >= abs((np.sign(d) * r).sum()) - 1e-9).mean())


def holm(p):
    p = np.asarray(p, float); q = np.empty(len(p)); m = 0.0
    for k, i in enumerate(np.argsort(p, kind="stable")):
        m = max(m, min(1.0, (len(p) - k) * p[i])); q[i] = m
    return q


def ci(d):
    d = np.asarray(d, float); h = t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return d.mean(), d.mean() - h, d.mean() + h


def load():
    x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("step8/runs/*.csv"))], ignore_index=True)
    assert len(x) == 24000 and not x.duplicated(["p", "arm", "family", "seed", "layout_seed"]).any()
    assert (x.groupby(["p", "arm", "family", "seed"]).size() == 50).all()
    x["reached"], x["crashed"], x["timed_out"] = [(x.outcome == o) * 100.0 for o in ("success", "collision", "timeout")]
    # secondary rule: the run ends when the robot believes that it has arrived
    early = (x.believed_step >= 0) & ((x.believed_step < x.steps) | (x.outcome != "success"))
    x["b_reached"], x["b_crashed"], x["b_timed_out"] = [(~early & (x.outcome == o)) * 100.0 for o in ("success", "collision", "timeout")]
    x["b_off"] = early * 100.0
    x["b_off_dist"] = np.where(early, x.believed_true_dist_m, np.nan)
    return x


def main():
    x = load(); O = ["reached", "crashed", "timed_out", "b_reached", "b_crashed", "b_timed_out", "b_off"]
    fam = x.groupby(["p", "arm", "family", "seed"])[O].mean()
    pol = fam.groupby(["p", "arm", "seed"]).mean()
    out = pol.groupby(["p", "arm"]).agg(["mean", "std"]).round(2); out.to_csv("step8/outcomes.csv")
    print(pol.groupby(["p", "arm"]).mean().round(1).to_string())
    P = lambda p, a, o: pol.loc[(p, a), o].sort_index().to_numpy()
    rows = []
    for h, L in (("H20 layer - no layer", [(p, o, P(p, "planner", o) - P(p, "none", o)) for p in LEV[1:] for o in ("reached", "crashed")]),
                 ("H21 with layer: error - exact", [(p, o, P(p, "planner", o) - P(0.0, "planner", o)) for p in LEV[1:] for o in ("reached", "crashed")])):
        q = holm([exact(d) for *_, d in L])
        rows += [[h, p, o, *ci(d), exact(d), k] for (p, o, d), k in zip(L, q)]
    H = pd.DataFrame(rows, columns=["hypothesis", "p_error", "outcome", "diff", "lo", "hi", "p_raw", "p_holm"]); H.round(4).to_csv("step8/hypotheses.csv", index=False)
    print("\n", H.round(3).to_string(index=False))
    D = []
    for o in ("reached", "crashed"):
        b0 = P(0.0, "planner", o) - P(0.0, "none", o); D.append(["layer - no layer, exact position", 0.0, o, *ci(b0)])
        for p in LEV[1:]:
            D.append(["change in the layer's benefit", p, o, *ci(P(p, "planner", o) - P(p, "none", o) - b0)])
            D.append(["no layer: error - exact", p, o, *ci(P(p, "none", o) - P(0.0, "none", o))])
    D = pd.DataFrame(D, columns=["comparison", "p_error", "outcome", "diff", "lo", "hi"]); D.round(4).to_csv("step8/descriptive_differences.csv", index=False)
    print("\n", D.round(2).to_string(index=False))
    e = fam.groupby(["family", "p", "arm"]).mean().round(1).loc[FAM]; e.to_csv("step8/outcomes_by_environment.csv"); print("\n", e.to_string())
    g = x.groupby(["p", "arm"]).agg(path=("path_m", "median"), error_median=("final_error_m", "median"), error_p90=("final_error_m", lambda s: s.quantile(.9)), error_max=("final_error_m", "max"), off_dist=("b_off_dist", "median"), planner_share=("fallback_steps", "sum"), steps=("steps", "sum"))
    g["planner_share"] = 100 * g.planner_share / g.steps; print("\n", g.round(3).to_string())


if __name__ == "__main__":
    main()
