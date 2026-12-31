"""Step 6 follow-up (exploratory): the planner layer when it knows the command delay or the true braking limit. See step6/DESIGN.md."""
import os, sys, time
from dataclasses import replace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from navsim import TEST_FAMILIES
import step3_online as S3, step4 as S4, step5 as S5, step6 as S6

SEEDS = S6.SETS["sens"]
CONDS = ("delay100", "delay200", "weak")


class InformedLayer(S5.Layer):
    """Layer v2 whose planner uses the true acceleration limit and plans from the state predicted for the moment its command acts."""

    def __init__(self, env, layout_seed):
        super().__init__(env, layout_seed, "v2")
        self.R_true = replace(env.R, a_max=env.a_true)
        self.dwa.R, self.R_slow = self.R_true, replace(env.R, a_max=env.a_true / 2)

    def predict(self):
        """Displacement (x, y, yaw) in the present robot frame and the speeds after the commands already on their way."""
        e, R, dt = self.env, self.env.R, self.env.S.timestep * self.env.S.substeps
        x = y = th = 0.0
        v, w = e.v, e.w
        for vc, wc in e.queue:
            v = float(np.clip(vc, v - e.a_true * dt, v + e.a_true * dt))
            w = float(np.clip(wc, w - R.alpha_max * dt, w + R.alpha_max * dt))
            x, y, th = x + v * dt * np.cos(th + w * dt / 2), y + v * dt * np.sin(th + w * dt / 2), th + w * dt
        return x, y, th, v, w

    def command(self, obs):
        scan, lidar = self.scan(obs)
        trig = S4.TRIGGER
        if self.sense.cautious:
            trig, self.dwa.R = S4.TRIGGER_CAUTIOUS, self.R_slow
        dist, bearing = self.env.goal_vector()
        x, y, th, v, w = self.predict()
        seen = scan
        if self.env.queue:
            ang, top = self.env.angles, self.env.R.range_max
            hit = scan < top - 1e-3
            px, py = scan[hit] * np.cos(ang[hit]) - x, scan[hit] * np.sin(ang[hit]) - y
            r, a = np.hypot(px, py), np.arctan2(py, px) - th
            seen = np.full(self.n, top)
            np.minimum.at(seen, np.round(a / (2 * np.pi / self.n)).astype(int) % self.n, np.minimum(r, top))
            gx, gy = dist * np.cos(bearing) - x, dist * np.sin(bearing) - y
            dist, bearing = float(np.hypot(gx, gy)), float((np.arctan2(gy, gx) - th + np.pi) % (2 * np.pi) - np.pi)
        a = self.env.action_from_command(*self.dwa.act(seen, dist, bearing, v, w))
        near = min(scan.min(), seen.min()) < trig
        return near, a, bool(near and lidar.min() >= trig)


def drive(model, family, seeds, cond):
    robot, delay, a_true = S6.CONDITIONS[cond]
    rows = []
    for s in seeds:
        env = S6.FastEnv(family, robot, delay, a_true, seed=s)
        obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
        L, fb, term, trunc = InformedLayer(env, s), 0, False, False
        while not (term or trunc):
            near, a, _ = L.command(obs)
            fb += near
            if not near:
                a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            L.after_step()
        rows.append({"layout_seed": s, "outcome": S3.outcome_of(info), "steps": info["t"], "fallback_steps": fb, "cautious": L.cautious})
    return pd.DataFrame(rows)


def job(a):
    torch.set_num_threads(1)
    cond, family, seed = a
    path = f"{S6.RUNS}/informed_{cond}_{family}_s{seed}.csv"
    if os.path.exists(path):
        return a, "skipped"
    try:
        S6._save(path, drive(PPO.load(S3.pretrained(seed), device="cpu"), family, SEEDS, cond), cond=cond, layer="informed", family=family, seed=seed)
        return a, "done"
    except Exception as e:
        return a, f"ERROR {type(e).__name__}: {e}"


if __name__ == "__main__":
    import multiprocessing as mp
    model = PPO.load(S3.pretrained(0), device="cpu")           # with no delay and true braking it must equal the ordinary layer
    a, b = drive(model, "dense", range(5200, 5215), "nominal"), S6.drive(model, "dense", range(5200, 5215), "planner")
    assert (a.outcome.values == b.outcome.values).all() and (a.steps.values == b.steps.values).all()
    print("identical to the ordinary layer when nothing is changed", flush=True)
    J, t = [(c, f, p) for p in range(10) for c in CONDS for f in TEST_FAMILIES], time.time()
    with mp.get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 1) as pool:
        for i, r in enumerate(pool.imap_unordered(job, J)):
            if r[1].startswith("ERROR") or i % 18 == 0:
                print(i + 1, len(J), round((time.time() - t) / 60, 1), r, flush=True)
    print("finished", flush=True)
