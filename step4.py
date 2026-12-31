"""Step 4 - longer learning streams, a learning-rate check on validation layouts, and safety layer v2.

Reuses Step 3's pieces (step3_online.py): ReplayPPO, replay_states, teacher_means, pretrained, dwa_params,
outcome_of, StopAtStreamEnd.

Safety layer v2 (used only by the 'fallback2' and 'dwa2' arms; the policy's observation is unchanged):
  (a) low range ring: 36 horizontal rays at 0.05 m above ground, 1.5 m range, same noise model as the LiDAR,
      drawn from its own random stream (seeded by the layout seed) so the LiDAR noise matches Step 3 exactly.
      The safety layer (trigger and DWA) sees the element-wise minimum of the LiDAR and the ring.
  (b) slip detector: wheel-encoder speed (wheel joint rate x radius) against true forward body speed (an IMU on a
      real robot). If the slip ratio over the last 1 s (10 control steps) exceeds 0.15, the layer switches to
      cautious mode for the rest of the episode: it takes over at 0.60 m instead of 0.35 m and DWA plans with half
      the deceleration limit.
Arms
  lr check   'online' with learning rate 1e-4, 3e-4 or 1e-3 on validation layouts 5000-5599 (seeds 0 and 1)
  long       'online', 'replay' (chosen rate), 'frozen', 'dwa' on layouts 6000-6999
  v2         'fallback2' (online, Step 3 settings, safety layer v2) and 'dwa2' (DWA with v2 sensing) on 2000-2299
Resumable by run: a finished run (its episode CSV) is skipped.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, os, time
from collections import deque
from dataclasses import replace
import numpy as np
import pandas as pd
import gymnasium as gym
import mujoco
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from navsim import RoverEnv, DWA, TEST_FAMILIES
import step3_online as S3

OUT = "step4"
RUNS = os.path.join(OUT, "runs")
MODELS = os.path.join(OUT, "models")
REG = os.path.join(OUT, "registry.json")
VAL_SEEDS = list(range(5000, 5600))
LONG_SEEDS = list(range(6000, 7000))
STEP3_SEEDS = list(range(2000, 2300))
LR_CANDIDATES = (1e-4, 3e-4, 1e-3)
LOW_N, LOW_H, LOW_RANGE = 36, 0.05, 1.5
SLIP_THRESH, SLIP_WINDOW = 0.15, 10
TRIGGER, TRIGGER_CAUTIOUS = 0.35, 0.60
for d in (RUNS, MODELS):
    os.makedirs(d, exist_ok=True)


def reg_put(k, v):
    r = json.load(open(REG)) if os.path.exists(REG) else {}
    r[k] = v
    tmp = REG + ".tmp"
    json.dump(r, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, REG)


def online_kw(lr):
    return {"learning_rate": lr, "n_steps": 512, "batch_size": 128, "n_epochs": 5}


# ------------------------------------------------------------------ safety layer v2 sensing
class SafetySense:
    """Low range ring and slip detector for one RoverEnv episode."""

    def __init__(self, env, layout_seed):
        self.env = env
        self.rng = np.random.default_rng([layout_seed, 777])
        self.ang = np.arange(LOW_N) * 2 * np.pi / LOW_N
        self.gid = np.zeros(LOW_N, np.int32)
        self.dist = np.zeros(LOW_N, np.float64)
        m = env.m
        self.dof_l = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wl")]
        self.dof_r = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wr")]
        self.hist = deque(maxlen=SLIP_WINDOW)
        self.cautious = False
        self.slip_ratio = 0.0

    def low_ring(self):
        e, R = self.env, self.env.R
        _, _, yaw = e.pose()
        pnt = e.d.site_xpos[e.lidar_site].copy()
        pnt[2] -= (R.lidar_height - LOW_H)
        a = yaw + self.ang
        vec = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1).ravel()
        mujoco.mj_multiRay(e.m, e.d, pnt, vec, e.ray_group, 1, e.rover_id, self.gid, self.dist, None, LOW_N, LOW_RANGE)
        r = np.where(self.dist < 0, LOW_RANGE, np.minimum(self.dist, LOW_RANGE))
        if e.noise:
            r = r + self.rng.normal(0, R.noise_std, r.shape)
            r = np.where(self.rng.random(r.shape) < R.dropout, LOW_RANGE, r)
            r = np.clip(r, 0.0, LOW_RANGE)
        return r

    def merged_scan(self, lidar):
        """Element-wise minimum of the 72-beam LiDAR and the 36-ray ring (ring readings at its range count as no hit)."""
        low = self.low_ring()
        low = np.where(low >= LOW_RANGE - 1e-6, self.env.R.range_max, low)
        n = len(lidar)                      # 72 beams at 5 deg; ring beam k sits at 10k deg = LiDAR beam 2k
        up = np.full(n, self.env.R.range_max)
        up[0::2] = low
        up[1::2] = np.minimum(low, np.roll(low, -1))
        return np.minimum(lidar, up), float(low.min())

    def update_slip(self):
        e, R = self.env, self.env.R
        _, _, yaw = e.pose()
        vb = float(e.d.qvel[0] * np.cos(yaw) + e.d.qvel[1] * np.sin(yaw))
        vw = float((e.d.qvel[self.dof_l] + e.d.qvel[self.dof_r]) / 2 * R.wheel_radius)
        self.hist.append((abs(vw - vb), max(abs(vw), 0.05)))
        if len(self.hist) == SLIP_WINDOW:
            num, den = map(sum, zip(*self.hist))
            self.slip_ratio = num / den
            if self.slip_ratio > SLIP_THRESH:
                self.cautious = True
        return self.cautious


def make_dwa(R):
    return DWA(R, **S3.dwa_params())


# ------------------------------------------------------------------ stream environment
class StreamEnv4(gym.Env):
    """Fixed layout sequence of one family. safety: None, 'v1' (Step 3's fallback) or 'v2'."""

    def __init__(self, family, layout_seeds, safety=None):
        self.env = RoverEnv(families=(family,), seed=0)
        self.family, self.seeds, self.safety = family, list(layout_seeds), safety
        self.observation_space, self.action_space = self.env.observation_space, self.env.action_space
        self.idx, self.exhausted, self.log = -1, False, []
        self.n = self.env.R.n_beams
        self.R_slow = replace(self.env.R, a_max=self.env.R.a_max / 2)

    def reset(self, seed=None, options=None):
        self.idx += 1
        if self.idx >= len(self.seeds):
            self.exhausted = True
            self.idx = len(self.seeds) - 1
        s = self.seeds[self.idx]
        obs, info = self.env.reset(seed=s, options={"family": self.family, "layout_seed": s})
        self.obs, self.ret, self.fb_steps, self.low_trig = obs, 0.0, 0, 0
        self.dwa = make_dwa(self.env.R) if self.safety else None
        self.sense = SafetySense(self.env, s) if self.safety == "v2" else None
        return obs, info

    def step(self, action):
        took_over = False
        if self.safety:
            lidar = self.obs[:self.n].astype(float) * self.env.R.range_max
            dist, bearing = self.env.goal_vector()
            trig = S3.FALLBACK_DIST
            scan = lidar
            if self.safety == "v2":
                scan, low_min = self.sense.merged_scan(lidar)
                if self.sense.cautious:
                    trig, self.dwa.R = TRIGGER_CAUTIOUS, self.R_slow
            v, w = self.dwa.act(scan, dist, bearing, self.env.v, self.env.w)
            if scan.min() < trig:
                action, took_over = self.env.action_from_command(v, w), True
                if self.safety == "v2" and lidar.min() >= trig:
                    self.low_trig += 1
        obs, r, term, trunc, info = self.env.step(action)
        if self.safety == "v2":
            self.sense.update_slip()
        if took_over:
            r += S3.FALLBACK_PENALTY
            self.fb_steps += 1
        self.obs, self.ret = obs, self.ret + r
        if (term or trunc) and not self.exhausted:
            self.log.append({"episode": self.idx, "layout_seed": self.seeds[self.idx], "outcome": S3.outcome_of(info),
                             "steps": info["t"], "fallback_steps": self.fb_steps, "ring_only_takeovers": self.low_trig,
                             "cautious": bool(self.sense.cautious) if self.sense else False, "ep_return": round(self.ret, 3)})
        return obs, r, term, trunc, info


# ------------------------------------------------------------------ runs
def run_path(tag, family, arm, seed):
    return os.path.join(RUNS, f"{tag}_{family}_{arm}_s{seed}.csv")


def _write(path, df, family, arm, seed):
    df.insert(0, "family", family); df.insert(1, "arm", arm); df.insert(2, "seed", seed)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def run_learning(tag, family, arm, seed, seeds, lr):
    """arm: 'online', 'replay' or 'fallback2'. tag names the experiment (lr<rate>, long, v2)."""
    path = run_path(tag, family, arm, seed)
    if os.path.exists(path):
        return "skipped"
    torch.set_num_threads(1)
    t0 = time.time()
    senv = StreamEnv4(family, seeds, safety="v2" if arm == "fallback2" else None)
    venv = DummyVecEnv([lambda: senv])
    cls = S3.ReplayPPO if arm == "replay" else PPO
    model = cls.load(S3.pretrained(seed), env=venv, device="cpu", custom_objects=online_kw(lr))
    model.set_random_seed(seed * 100 + TEST_FAMILIES.index(family))
    if arm == "replay":
        X = S3.replay_states()
        model.set_teacher(X, S3.teacher_means(seed, X))
    w0 = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()
    model.learn(total_timesteps=10**8, callback=S3.StopAtStreamEnd(senv), reset_num_timesteps=True)
    w1 = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach()
    if tag != "lrcheck":
        model.save(os.path.join(MODELS, f"{tag}_{family}_{arm}_s{seed}.zip"), exclude=["_rs", "_rt", "_rng", "distill_loss"])
    df = pd.DataFrame(senv.log)
    _write(path, df, family, arm, seed)
    meta = {"lr": lr, "episodes": len(df), "env_steps": int(df.steps.sum()), "wall_s": round(time.time() - t0, 1),
            "weight_change_l2": round(float((w1 - w0).norm()), 4), "any_nan_weight": bool(torch.isnan(w1).any())}
    if arm == "replay":
        meta["distill_loss_first_last"] = [round(model.distill_loss[0], 5), round(model.distill_loss[-1], 5)] if model.distill_loss else None
    reg_put(f"run_{os.path.basename(path)[:-4]}", meta)
    return meta


def run_fixed(tag, family, arm, seeds, seed=None):
    """'frozen' (deterministic PPO), 'dwa' (Step 1 DWA) or 'dwa2' (DWA with safety layer v2 sensing)."""
    path = run_path(tag, family, arm, seed if seed is not None else "x")
    if os.path.exists(path):
        return "skipped"
    torch.set_num_threads(1)
    t0 = time.time()
    model = PPO.load(S3.pretrained(seed), device="cpu") if arm == "frozen" else None
    rows = []
    for i, s in enumerate(seeds):
        env = RoverEnv(families=(family,), seed=s)
        obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
        ctl = make_dwa(env.R) if arm in ("dwa", "dwa2") else None
        sense = SafetySense(env, s) if arm == "dwa2" else None
        R_slow = replace(env.R, a_max=env.R.a_max / 2)
        term = trunc = False
        while not (term or trunc):
            if arm == "frozen":
                a, _ = model.predict(obs, deterministic=True)
            else:
                scan = obs[:env.R.n_beams].astype(float) * env.R.range_max
                if sense:
                    scan, _ = sense.merged_scan(scan)
                    if sense.cautious:
                        ctl.R = R_slow
                dist, bearing = env.goal_vector()
                a = env.action_from_command(*ctl.act(scan, dist, bearing, env.v, env.w))
            obs, _, term, trunc, info = env.step(a)
            if sense:
                sense.update_slip()
        rows.append({"episode": i, "layout_seed": s, "outcome": S3.outcome_of(info), "steps": info["t"], "fallback_steps": 0,
                     "ring_only_takeovers": 0, "cautious": bool(sense.cautious) if sense else False})
    _write(path, pd.DataFrame(rows), family, arm, seed if seed is not None else -1)
    return {"episodes": len(rows), "wall_s": round(time.time() - t0, 1)}


def layout_check(args):
    """Pool worker for the layout step: (family, layout_seed) -> (family, seed, solvable)."""
    from navsim.world import make_layout, solvable
    fam, s = args
    return fam, s, bool(solvable(make_layout(fam, s)))


def job(args):
    """Pool worker: ('learn', tag, family, arm, seed, lr) or ('fixed', tag, family, arm, seed)."""
    try:
        if args[0] == "learn":
            _, tag, family, arm, seed, lr = args
            seeds = {"lrcheck": VAL_SEEDS, "long": LONG_SEEDS, "v2": STEP3_SEEDS}[tag]
            return args, run_learning(tag if tag != "lrcheck" else f"lr{lr:g}", family, arm, seed, seeds, lr)
        _, tag, family, arm, seed = args
        seeds = {"long": LONG_SEEDS, "v2": STEP3_SEEDS}[tag]
        return args, run_fixed(tag, family, arm, seeds, seed)
    except Exception as e:
        return args, f"ERROR {type(e).__name__}: {e}"
