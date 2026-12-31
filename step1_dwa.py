"""Step 1 - DWA baseline: tune on training families only, then evaluate on every family.

Seed policy (fixed in advance)
  tuning layouts : seeds 1000-1014 of 'sparse' and 'dense'   (never used for evaluation)
  eval layouts   : seeds 0-49 of every family                (the same seeds later serve all arms)
Every episode's outcome is written to CSV; summaries go to step1/registry.json.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, os, time, itertools
import numpy as np
import pandas as pd
from multiprocessing import Pool
from navsim import RoverEnv, RobotCfg, DWA, ALL_FAMILIES, TRAIN_FAMILIES

REG = "step1/registry.json"
TUNE_SEEDS = list(range(1000, 1015))
EVAL_SEEDS = list(range(50))
GRID = {"safety_margin": [0.05, 0.10, 0.15], "w_clear": [0.3, 0.6], "w_heading": [0.1, 0.3], "horizon": [1.5, 2.5]}


def reg_put(k, v):
    r = json.load(open(REG)) if os.path.exists(REG) else {}
    r[k] = v
    tmp = REG + ".tmp"
    json.dump(r, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, REG)


def run_episode(args):
    family, seed, params = args
    env = RoverEnv(families=(family,), seed=seed)
    obs, info = env.reset(seed=seed, options={"family": family, "layout_seed": seed})
    ctl = DWA(env.R, **params)
    path, min_clear, t0 = 0.0, np.inf, time.time()
    prev = env.pose()
    term = trunc = False
    n = env.R.n_beams
    while not (term or trunc):
        scan = obs[:n].astype(float) * env.R.range_max      # the same noisy scan the RL policy would see
        dist, bearing = env.goal_vector()
        v, w = ctl.act(scan, dist, bearing, env.v, env.w)
        obs, r, term, trunc, info = env.step(env.action_from_command(v, w))
        min_clear = min(min_clear, float(obs[:n].min()) * env.R.range_max)
        p = env.pose()
        path += float(np.hypot(p[0] - prev[0], p[1] - prev[1]))
        prev = p
    outcome = "success" if info["success"] else ("collision" if info["collision"] else "timeout")
    return {"family": family, "layout_seed": seed, "outcome": outcome, "steps": env.t, "time_s": env.t * 0.1,
            "path_m": round(path, 3), "final_dist_m": round(info["dist"], 3), "min_scan_m": round(min_clear, 3),
            "wall_s": round(time.time() - t0, 3), **{f"p_{k}": v for k, v in params.items()}}


def summarise(df, by):
    g = df.groupby(by)
    out = g["outcome"].value_counts(normalize=True).unstack(fill_value=0.0)
    for col in ("success", "collision", "timeout"):
        if col not in out:
            out[col] = 0.0
    out = out[["success", "collision", "timeout"]]
    out["n"] = g.size()
    out["mean_time_success_s"] = df[df.outcome == "success"].groupby(by)["time_s"].mean()
    return out


def tune(procs=2):
    path = "step1/dwa_tuning.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        combos = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]
        jobs = [(f, s, p) for p in combos for f in TRAIN_FAMILIES for s in TUNE_SEEDS]
        with Pool(procs) as pool:
            df = pd.DataFrame(pool.map(run_episode, jobs, chunksize=4))
        df.to_csv(path, index=False)
    pcols = [c for c in df.columns if c.startswith("p_")]
    s = summarise(df, pcols).reset_index().sort_values(["success", "collision"], ascending=[False, True])
    best = {c[2:]: (float(s.iloc[0][c]) if c != "p_horizon" else float(s.iloc[0][c])) for c in pcols}
    reg_put("dwa_tuning", {"grid": GRID, "tune_seeds": [TUNE_SEEDS[0], TUNE_SEEDS[-1]], "episodes": len(df),
                           "best_params": best, "best_success": float(s.iloc[0]["success"]),
                           "table": s.round(3).to_dict(orient="records")})
    return s, best


def evaluate(best, procs=2):
    path = "step1/dwa_eval.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        jobs = [(f, s, best) for f in ALL_FAMILIES for s in EVAL_SEEDS]
        with Pool(procs) as pool:
            df = pd.DataFrame(pool.map(run_episode, jobs, chunksize=4))
        df.to_csv(path, index=False)
    s = summarise(df, "family").reindex(list(ALL_FAMILIES))
    # Wilson 95% interval for each success rate
    z = 1.96
    n, p = s["n"], s["success"]
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    s["success_ci_lo"], s["success_ci_hi"] = centre - half, centre + half
    reg_put("dwa_eval", {"params": best, "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
                         "per_family": s.round(3).reset_index().to_dict(orient="records"),
                         "mean_wall_s_per_episode": round(float(df["wall_s"].mean()), 3)})
    return s
