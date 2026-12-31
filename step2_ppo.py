"""Step 2 - PPO pre-training on the training families (sparse, dense) and frozen-policy evaluation.

Resumable: the latest model and a small state record are saved about every CKPT_MIN minutes; calling
train_seed() again continues from them (timesteps and weights; the environments' random streams restart,
so a resumed run is not bit-identical to an uninterrupted one). A finished seed is skipped.
Every training episode's outcome is appended to step2/train_episodes_s{seed}.csv.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, os, time
import numpy as np
import pandas as pd
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from navsim import RoverEnv, ALL_FAMILIES, TRAIN_FAMILIES

OUT = "step2"
CKPT = os.path.join(OUT, "ckpt")
REG = os.path.join(OUT, "registry.json")
CKPT_MIN = 8.0
N_ENVS = 4
EVAL_SEEDS = list(range(50))           # never used in training (training layouts are drawn >= 1,000,000)
PPO_KW = dict(learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95,
              clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
              policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])))
os.makedirs(CKPT, exist_ok=True)


def reg_put(k, v):
    r = json.load(open(REG)) if os.path.exists(REG) else {}
    r[k] = v
    tmp = REG + ".tmp"
    json.dump(r, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, REG)


class OutcomeLog(gym.Wrapper):
    """Records family, layout seed, outcome, length and return of every finished episode."""

    def __init__(self, env, buffer):
        super().__init__(env)
        self.buffer = buffer

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        assert info["layout_seed"] >= 10**6, "a training layout used a reserved seed"
        self.fam, self.lseed, self.ret = info["family"], info["layout_seed"], 0.0
        return obs, info

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self.ret += r
        if term or trunc:
            out = "success" if info["success"] else ("collision" if info["collision"] else "timeout")
            self.buffer.append({"family": self.fam, "layout_seed": self.lseed, "outcome": out,
                                "steps": info["t"], "ep_return": round(self.ret, 3)})
        return obs, r, term, trunc, info


class Checkpointer(BaseCallback):
    def __init__(self, seed, buffer, total):
        super().__init__()
        self.seed, self.buffer, self.total = seed, buffer, total
        self.last = time.time()

    def _flush(self):
        path = os.path.join(OUT, f"train_episodes_s{self.seed}.csv")
        if self.buffer:
            df = pd.DataFrame(self.buffer)
            df.insert(0, "seed", self.seed)
            df.insert(1, "timesteps", self.num_timesteps)
            df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            self.buffer.clear()
        self.model.save(os.path.join(CKPT, f"ppo_seed{self.seed}_latest"))
        st = {"seed": self.seed, "timesteps": int(self.num_timesteps), "total": self.total,
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(st, open(os.path.join(CKPT, f"state_s{self.seed}.json"), "w"))
        self.last = time.time()

    def _on_step(self):
        if time.time() - self.last >= CKPT_MIN * 60:
            self._flush()
        return True

    def _on_training_end(self):
        self._flush()


def make_venv(seed, buffer):
    def thunk(rank):
        return lambda: OutcomeLog(RoverEnv(families=TRAIN_FAMILIES, seed=seed * 1000 + rank), buffer)
    return DummyVecEnv([thunk(i) for i in range(N_ENVS)])


def train_seed(seed, total_steps):
    """Train (or continue training) one seed up to total_steps. Returns a small summary dict."""
    torch.set_num_threads(1)
    final = os.path.join(OUT, f"ppo_seed{seed}_{total_steps // 1000}k.zip")
    if os.path.exists(final):
        return {"seed": seed, "status": "already finished", "model": final}
    buffer = []
    venv = make_venv(seed, buffer)
    latest = os.path.join(CKPT, f"ppo_seed{seed}_latest.zip")
    t0 = time.time()
    if os.path.exists(latest):
        model = PPO.load(latest, env=venv, device="cpu")
        done = model.num_timesteps
        resumed = True
    else:
        model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **PPO_KW)
        done, resumed = 0, False
    remaining = total_steps - done
    if remaining > 0:
        model.learn(remaining, callback=Checkpointer(seed, buffer, total_steps), reset_num_timesteps=False)
    model.save(final)
    wall = time.time() - t0
    out = {"seed": seed, "status": "finished", "resumed_from": done, "resumed": resumed,
           "timesteps": int(model.num_timesteps), "wall_s_this_call": round(wall),
           "steps_per_s_this_call": round(max(remaining, 0) / max(wall, 1e-9), 1), "model": final}
    reg_put(f"train_s{seed}_{total_steps // 1000}k", out)
    return out


def eval_job(args):
    """Pool worker: (model_path, tag, families) -> per-episode DataFrame."""
    path, tag, families = args
    return evaluate(path, families=families, tag=tag)


def evaluate(model_path, families=ALL_FAMILIES, layout_seeds=EVAL_SEEDS, tag=None):
    """Frozen policy, deterministic actions, fixed evaluation layouts. Returns one row per episode."""
    torch.set_num_threads(1)
    model = PPO.load(model_path, device="cpu")
    rows = []
    for fam in families:
        for s in layout_seeds:
            env = RoverEnv(families=(fam,), seed=s)
            obs, info = env.reset(seed=s, options={"family": fam, "layout_seed": s})
            ret, term, trunc = 0.0, False, False
            while not (term or trunc):
                a, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(a)
                ret += r
            out = "success" if info["success"] else ("collision" if info["collision"] else "timeout")
            rows.append({"model": tag or os.path.basename(model_path), "family": fam, "layout_seed": s,
                         "outcome": out, "steps": info["t"], "time_s": info["t"] * 0.1,
                         "final_dist_m": round(info["dist"], 3), "ep_return": round(ret, 3)})
    return pd.DataFrame(rows)
