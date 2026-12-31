"""Step 7 - does the layer recover on a delayed or weakly braked robot when its takeover distance satisfies the stopping
condition d > r + v*tau + v^2/(2b)?  See step7/DESIGN.md, written before the runs. Uses Step 6's robots and layers.
Resumable by run.   python step7.py check | run [processes]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from navsim import TEST_FAMILIES
import step3_online as S3, step4 as S4, step5 as S5, step6 as S6, step6_extra as X6

OUT, RUNS = "step7", "step7/runs"
os.makedirs(RUNS, exist_ok=True)
SEEDS = list(range(9000, 9030))
V = S6.N.v_max


def extra(cond):
    """Distance the change adds to r + v*tau + v^2/(2b)."""
    robot, delay, a_true = S6.CONDITIONS[cond]
    return V * 0.1 * delay + V ** 2 / 2 * (1 / (a_true or robot.a_max) - 1 / robot.a_max)


class LongLayer(S5.Layer):
    """The ordinary layer with `add` metres added to both takeover distances."""

    def __init__(self, env, s, add):
        super().__init__(env, s, "v2")
        self.add = add

    def command(self, obs):
        scan, lidar = self.scan(obs)
        trig = S4.TRIGGER + self.add
        if self.sense.cautious:
            trig, self.dwa.R = S4.TRIGGER_CAUTIOUS + self.add, self.R_slow
        dist, bearing = self.env.goal_vector()
        a = self.env.action_from_command(*self.dwa.act(scan, dist, bearing, self.env.v, self.env.w))
        near = scan.min() < trig
        return near, a, bool(near and lidar.min() >= trig)


class LongInformedLayer(X6.InformedLayer):
    """Step 6's informed layer with `add` metres added. It reads the module constants, so they are raised only during its call."""

    def __init__(self, env, s, add):
        super().__init__(env, s)
        self.add = add

    def command(self, obs):
        t, c = S4.TRIGGER, S4.TRIGGER_CAUTIOUS
        S4.TRIGGER, S4.TRIGGER_CAUTIOUS = t + self.add, c + self.add
        try:
            return super().command(obs)
        finally:
            S4.TRIGGER, S4.TRIGGER_CAUTIOUS = t, c


def layer_for(arm, env, s, cond):
    if arm == "none":
        return None
    if arm == "planner":
        return LongLayer(env, s, 0.0)
    if arm == "planner_long":
        return LongLayer(env, s, extra(cond) if cond != "nominal" else 0.125)
    return LongInformedLayer(env, s, extra(cond) if arm == "informed_long" else 0.0)


def drive(model, family, seeds, cond, arm):
    robot, delay, a_true = S6.CONDITIONS[cond]
    rows = []
    for s in seeds:
        env = S6.FastEnv(family, robot, delay, a_true, seed=s)
        obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
        L, fb, term, trunc = layer_for(arm, env, s, cond), 0, False, False
        while not (term or trunc):
            near, a, _ = L.command(obs) if L else (False, None, False)
            fb += near
            if not near:
                a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            if L:
                L.after_step()
        rows.append({"layout_seed": s, "outcome": S3.outcome_of(info), "steps": info["t"], "fallback_steps": fb, "cautious": L.cautious if L else False})
    return pd.DataFrame(rows)


ARMS = [(c, a) for c in ("weak", "delay100", "delay200") for a in ("none", "planner", "planner_long", "informed", "informed_long")] + \
       [("nominal", a) for a in ("none", "planner", "planner_long")]


def job(j):
    torch.set_num_threads(1)
    cond, arm, family, seed = j
    path = f"{RUNS}/{cond}_{arm}_{family}_s{seed}.csv"
    if os.path.exists(path):
        return j, "skipped"
    try:
        S6._save(path, drive(PPO.load(S3.pretrained(seed), device="cpu"), family, SEEDS, cond, arm), cond=cond, arm=arm, family=family, seed=seed)
        return j, "done"
    except Exception as e:
        return j, f"ERROR {type(e).__name__}: {e}"


def check():
    """The new code must reproduce Step 6 when nothing is added."""
    f = pd.read_csv("step6/frozen_episodes.csv"); i = pd.read_csv("step6/informed_episodes.csv"); n = ok = 0
    for seed in (0, 7):
        m = PPO.load(S3.pretrained(seed), device="cpu")
        for cond in ("weak", "delay100", "delay200", "nominal"):
            for arm in ("none", "planner", "informed"):
                if cond == "nominal" and arm == "informed":
                    continue
                for fam in TEST_FAMILIES:
                    new = drive(m, fam, range(8500, 8503), cond, arm)
                    old = i[i.cond == cond] if arm == "informed" else f[(f.cond == cond) & (f.layer == arm)]
                    old = old[(old.family == fam) & (old.seed == seed)].drop_duplicates("layout_seed").set_index("layout_seed").loc[[8500, 8501, 8502]]
                    n += 3
                    ok += int(((new.outcome.values == old.outcome.values) & (new.steps.values == old.steps.values)).sum())
    print(f"{ok} of {n} runs identical to Step 6; extra distances", {c: round(extra(c), 3) for c in ("delay100", "delay200", "weak")}, flush=True)
    assert ok == n


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        import multiprocessing as mp
        J, t = [(c, a, f, p) for p in range(10) for c, a in ARMS for f in TEST_FAMILIES], time.time()
        with mp.get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as pool:
            for k, r in enumerate(pool.imap_unordered(job, J)):
                if r[1].startswith("ERROR") or k % 54 == 0:
                    print(k + 1, len(J), round((time.time() - t) / 60, 1), "min", r, flush=True)
        print("finished", flush=True)
