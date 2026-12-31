"""Step 8 - does the safety layer still help when the robot's position estimate drifts?  See step8/DESIGN.md, written before the runs.
Resumable by run.   python step8.py check | run [processes]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from navsim import TEST_FAMILIES
import step3_online as S3, step5 as S5, step6 as S6

OUT, RUNS = "step8", "step8/runs"
os.makedirs(RUNS, exist_ok=True)
SEEDS = list(range(10000, 10050))
LEVELS = (0.0, 0.02, 0.05, 0.10)     # metres of position error per metre driven
SPAN = 8.0                           # m; heading error per metre is 2p/SPAN rad


class DriftEnv(S6.FastEnv):
    """FastEnv whose controllers see the goal from a drifting pose estimate. Success is still judged by the true pose."""

    def __init__(self, family, p, seed):
        super().__init__(family, seed=seed)
        self.p, self.truth, self.path, self.last = p, True, 0.0, None
        r = np.random.default_rng([8, seed])            # own generator: the LiDAR noise stays as it was
        a = r.uniform(0, 2 * np.pi)
        self.dir, self.sign = np.array([np.cos(a), np.sin(a)]), r.choice([-1.0, 1.0])

    def reset(self, seed=None, options=None):
        self.truth, self.path, self.last = True, 0.0, None
        return super().reset(seed, options)

    def error(self):
        return self.p * self.path * self.dir, self.sign * 2 * self.p / SPAN * self.path

    def goal_vector(self):
        if self.truth or self.p == 0:
            return super().goal_vector()
        x, y, yaw = self.pose()
        (ex, ey), eh = self.error()
        gx, gy = self.layout["goal"]
        dx, dy = gx - (x + ex), gy - (y + ey)
        return float(np.hypot(dx, dy)), float((np.arctan2(dy, dx) - yaw - eh + np.pi) % (2 * np.pi) - np.pi)

    def _obs(self, scan):
        x, y, _ = self.pose()
        if self.last is not None:
            self.path += float(np.hypot(x - self.last[0], y - self.last[1]))
        self.last, self.truth = (x, y), False           # from here on the controllers see the estimate
        return super()._obs(scan)

    def step(self, action):
        self.truth = True                               # goal reached and logged distance use the true pose
        return super().step(action)


def drive(model, family, seeds, p, arm):
    rows = []
    for s in seeds:
        env = DriftEnv(family, p, s)
        obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
        L = S5.Layer(env, s, "v2") if arm == "planner" else None
        fb, term, trunc, b_step, b_dist = 0, False, False, -1, np.nan
        while not (term or trunc):
            near, a, _ = L.command(obs) if L else (False, None, False)
            fb += near
            if not near:
                a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            if L:
                L.after_step()
            if b_step < 0 and not info["collision"] and env.goal_vector()[0] < env.S.goal_tol:
                b_step, b_dist = info["t"], info["dist"]
        rows.append({"layout_seed": s, "outcome": S3.outcome_of(info), "steps": info["t"], "fallback_steps": fb, "cautious": L.cautious if L else False,
                     "path_m": env.path, "final_error_m": env.p * env.path, "final_dist_m": info["dist"], "believed_step": b_step, "believed_true_dist_m": b_dist})
    return pd.DataFrame(rows)


ARMS = [(p, a) for p in LEVELS for a in ("none", "planner")]


def job(j):
    torch.set_num_threads(1)
    p, arm, family, seed = j
    path = f"{RUNS}/p{round(p * 100):02d}_{arm}_{family}_s{seed}.csv"
    if os.path.exists(path):
        return j, "skipped"
    try:
        S6._save(path, drive(PPO.load(S3.pretrained(seed), device="cpu"), family, SEEDS, p, arm), p=p, arm=arm, family=family, seed=seed)
        return j, "done"
    except Exception as e:
        return j, f"ERROR {type(e).__name__}: {e}"


def check():
    """With zero error the new code must reproduce Step 7; with an error, the estimate must be off by exactly what the design says."""
    import glob
    old = pd.concat([pd.read_csv(f) for f in glob.glob("step7/runs/nominal_*.csv")])
    n = ok = 0
    for seed in (0, 7):
        m = PPO.load(S3.pretrained(seed), device="cpu")
        for arm in ("none", "planner"):
            for fam in TEST_FAMILIES:
                new = drive(m, fam, range(9000, 9003), 0.0, arm)
                o = old[(old.arm == arm) & (old.family == fam) & (old.seed == seed)].set_index("layout_seed").loc[[9000, 9001, 9002]]
                n += 3
                ok += int(((new.outcome.values == o.outcome.values) & (new.steps.values == o.steps.values) & (new.fallback_steps.values == o.fallback_steps.values)).sum())
    print(f"{ok} of {n} zero-error runs identical to Step 7")
    assert ok == n
    # one validation layout: rebuild the estimate by hand at every step
    env = DriftEnv("dense", 0.10, 5000)
    m = PPO.load(S3.pretrained(0), device="cpu")
    obs, _ = env.reset(seed=5000, options={"family": "dense", "layout_seed": 5000})
    P, worst, term, trunc = [env.pose()], 0.0, False, False
    while not (term or trunc):
        obs, _, term, trunc, info = env.step(m.predict(obs, deterministic=True)[0])
        P.append(env.pose())
        L = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(P, P[1:]))
        x, y, yaw = P[-1]; g = env.layout["goal"]
        ex, ey = x + .1 * L * env.dir[0], y + .1 * L * env.dir[1]
        d = np.hypot(g[0] - ex, g[1] - ey); b = np.arctan2(g[1] - ey, g[0] - ex) - (yaw + env.sign * .025 * L)
        worst = max(worst, abs(obs[72] - min(d / 6, 1)), abs(obs[73] - np.cos(b)), abs(obs[74] - np.sin(b)))
        assert abs(info["dist"] - np.hypot(g[0] - x, g[1] - y)) < 1e-9
    print(f"estimate rebuilt by hand over {len(P) - 1} steps, {L:.2f} m driven: largest difference in the observation {worst:.1e}; ended {S3.outcome_of(info)}")
    assert worst < 1e-5


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        import multiprocessing as mp
        J, t = [(p, a, f, s) for s in range(10) for p, a in ARMS for f in TEST_FAMILIES], time.time()
        with mp.get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as pool:
            for k, r in enumerate(pool.imap_unordered(job, J)):
                if r[1].startswith("ERROR") or k % 24 == 0:
                    print(k + 1, len(J), round((time.time() - t) / 60, 1), "min", r, flush=True)
        print("finished", flush=True)
