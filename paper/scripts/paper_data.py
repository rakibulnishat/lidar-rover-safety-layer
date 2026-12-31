"""Summaries behind Figures 6, 8 and 9 of the paper, computed from the raw episode files. Writes paper/data/*.csv.
Run from the top folder."""
import os, sys
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, pandas as pd
import step5_analysis as A5
OUT = "paper/data"; os.makedirs(OUT, exist_ok=True)
ORD = ["success", "collision", "timeout"]
FAMS = ["clutter", "corridor", "deadend", "moving", "slip", "low"]


def main():
    d, r = A5.load()
    d5 = {}
    for name, arms, lay in (("late", ["frozen", "online", "frozen_v2", "online_v2"], A5.LATE),):
        x = d[d.arm.isin(arms) & d.layout_seed.isin(lay)]
        t = x.groupby(["family", "arm"]).outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=ORD, fill_value=0).mul(100)
        per = x.assign(ok=x.outcome.eq("success")).groupby(["family", "arm", "seed"]).ok.mean().mul(100)
        t["success_sd_over_policies"] = per.groupby(["family", "arm"]).std(ddof=1)
        t["n_layout_runs"] = x.groupby(["family", "arm"]).size()
        t["n_layouts"] = x.groupby(["family", "arm"]).layout_seed.nunique()
        t.reset_index().to_csv(f"{OUT}/outcomes_{name}.csv", index=False); d5[name] = t
    # crash and success rates in blocks of 100 layouts along the stream, per policy
    s = pd.read_csv("step4/stream_episodes.csv", low_memory=False)
    s = s[(s.experiment == "long") & s.arm.isin(["frozen", "online", "replay"])].copy()
    s["block"] = s.episode // 100
    g = s.groupby(["family", "arm", "seed", "block"]).outcome.agg(crash=lambda o: o.eq("collision").mean() * 100, success=lambda o: o.eq("success").mean() * 100).reset_index()
    b = g.groupby(["family", "arm", "block"]).agg(crash_mean=("crash", "mean"), crash_sd=("crash", "std"), success_mean=("success", "mean"), success_sd=("success", "std"), n_policies=("seed", "nunique")).reset_index()
    b.to_csv(f"{OUT}/stream_blocks.csv", index=False)
    # learning minus frozen, both with the layer, per policy
    rows = []
    for test, src, a, c, lay in (("deployment", d, "online_v2", "frozen_v2", A5.LATE), ("exploration_off", r, "online_v2", "frozen", None)):
        diff = (A5.share(src, a, lay, "success") - A5.share(src, c, lay, "success")) * 100
        rows.append(diff.rename("diff").reset_index().assign(test=test))
    pd.concat(rows).to_csv(f"{OUT}/learning_added_per_policy.csv", index=False)
    return d5, b


if __name__ == "__main__":
    t, b = main()
    for k, v in t.items():
        print(k); print(v.round(1).to_string())
    print(b[b.block.isin([0, 9])].round(1).to_string())
