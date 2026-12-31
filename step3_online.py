"""Step 3 - learning on the job: five arms on fixed deployment streams of unseen layouts.

Arms
  dwa       tuned DWA from Step 1 (no learning)
  frozen    pre-trained PPO, deterministic actions, no learning
  online    pre-trained PPO keeps learning from one robot: update every 512 steps (lr 1e-4, batch 128, 5 epochs),
            stochastic actions (as a robot learning on the job would act)
  replay    online + after each update, 20 gradient steps pulling the policy's mean action back toward the
            pre-trained policy's on 50k stored training-family states (distillation replay, cf. CLEAR)
  fallback  online, but DWA drives whenever the nearest LiDAR reading is < 0.35 m; each take-over costs -0.1 reward
Streams: for each unseen family, layout seeds 2000-2299 in order, identical for every arm and seed; sensor noise is
seeded by the layout seed, so every arm meets the same layouts and the same noise.
Resumable by run: a finished run (its episode CSV) is skipped.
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
from navsim import RoverEnv, DWA, TEST_FAMILIES

OUT = "step3"
RUNS = os.path.join(OUT, "runs")
MODELS = os.path.join(OUT, "models")
REG = os.path.join(OUT, "registry.json")
STREAM_SEEDS = list(range(2000, 2300))
LEARNING_ARMS = ("online", "replay", "fallback")
ONLINE_KW = {"learning_rate": 1e-4, "n_steps": 512, "batch_size": 128, "n_epochs": 5}
FALLBACK_DIST = 0.35
FALLBACK_PENALTY = -0.1
REPLAY_STEPS, REPLAY_BATCH, REPLAY_STATES = 20, 256, 50_000
for d in (RUNS, MODELS):
    os.makedirs(d, exist_ok=True)


def reg_put(k, v):
    r = json.load(open(REG)) if os.path.exists(REG) else {}
    r[k] = v
    tmp = REG + ".tmp"
    json.dump(r, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, REG)


def dwa_params():
    return json.load(open("step1/registry.json"))["dwa_tuning"]["best_params"]


def pretrained(seed):
    return f"step2/ppo_seed{seed}_2000k.zip"


def outcome_of(info):
    return "success" if info["success"] else ("collision" if info["collision"] else "timeout")


# ------------------------------------------------------------------ stream environment
class StreamEnv(gym.Env):
    """Serves the fixed layout sequence of one family; optional DWA fallback inside the environment."""

    def __init__(self, family, layout_seeds=None, fallback=False):
        self.env = RoverEnv(families=(family,), seed=0)
        seeds = STREAM_SEEDS if layout_seeds is None else layout_seeds
        self.family, self.seeds, self.fallback = family, list(seeds), fallback
        self.observation_space, self.action_space = self.env.observation_space, self.env.action_space
        self.idx, self.exhausted, self.log = -1, False, []
        self.n = self.env.R.n_beams

    def reset(self, seed=None, options=None):
        self.idx += 1
        if self.idx >= len(self.seeds):
            self.exhausted = True
            self.idx = len(self.seeds) - 1            # keep serving the last layout; the callback stops learning
        s = self.seeds[self.idx]
        obs, info = self.env.reset(seed=s, options={"family": self.family, "layout_seed": s})
        self.obs, self.ret, self.fb_steps = obs, 0.0, 0
        self.dwa = DWA(self.env.R, **dwa_params()) if self.fallback else None
        return obs, info

    def step(self, action):
        took_over = False
        if self.fallback:
            scan = self.obs[:self.n].astype(float) * self.env.R.range_max
            dist, bearing = self.env.goal_vector()
            v, w = self.dwa.act(scan, dist, bearing, self.env.v, self.env.w)   # called every step to keep its history
            if scan.min() < FALLBACK_DIST:
                action, took_over = self.env.action_from_command(v, w), True
        obs, r, term, trunc, info = self.env.step(action)
        if took_over:
            r += FALLBACK_PENALTY
            self.fb_steps += 1
        self.obs, self.ret = obs, self.ret + r
        if (term or trunc) and not self.exhausted:
            self.log.append({"episode": self.idx, "layout_seed": self.seeds[self.idx], "outcome": outcome_of(info),
                             "steps": info["t"], "fallback_steps": self.fb_steps, "ep_return": round(self.ret, 3)})
        return obs, r, term, trunc, info


class StopAtStreamEnd(BaseCallback):
    def __init__(self, senv, replay=None):
        super().__init__()
        self.senv, self.replay = senv, replay

    def _on_step(self):
        return not self.senv.exhausted


# ------------------------------------------------------------------ replay (distillation)
def replay_states(path=os.path.join(OUT, "replay_states.npy")):
    """50k observations from the training families, driven by seed 0's pre-trained policy (deterministic),
    layout seeds 3000+ (never used elsewhere). Shared by all seeds; each seed's targets come from its own policy."""
    if os.path.exists(path):
        return np.load(path)
    model = PPO.load(pretrained(0), device="cpu")
    obs_list, s = [], 3000
    while sum(len(o) for o in obs_list) < REPLAY_STATES:
        fam = ("sparse", "dense")[s % 2]
        env = RoverEnv(families=(fam,), seed=s)
        obs, _ = env.reset(seed=s, options={"family": fam, "layout_seed": s})
        ep, term, trunc = [obs], False, False
        while not (term or trunc):
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(a)
            ep.append(obs)
        obs_list.append(np.array(ep, np.float32))
        s += 1
    X = np.concatenate(obs_list)[:REPLAY_STATES]
    np.save(path, X)
    return X


class ReplayPPO(PPO):
    """PPO whose every update is followed by distillation steps toward a fixed teacher on stored states."""

    def set_teacher(self, states, teacher_mean):
        self._rs = torch.as_tensor(states, dtype=torch.float32)
        self._rt = torch.as_tensor(teacher_mean, dtype=torch.float32)
        self._rng = np.random.default_rng(0)
        self.distill_loss = []

    def train(self):
        super().train()
        self.policy.set_training_mode(True)
        for _ in range(REPLAY_STEPS):
            idx = self._rng.integers(0, len(self._rs), REPLAY_BATCH)
            mean = self.policy.get_distribution(self._rs[idx]).distribution.mean
            loss = torch.nn.functional.mse_loss(mean, self._rt[idx])
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self.distill_loss.append(float(loss.detach()))


def teacher_means(seed, states):
    m = PPO.load(pretrained(seed), device="cpu")
    with torch.no_grad():
        return m.policy.get_distribution(torch.as_tensor(states)).distribution.mean.numpy()


# ------------------------------------------------------------------ runs
def run_path(family, arm, seed):
    return os.path.join(RUNS, f"{family}_{arm}_s{seed}.csv")


def run_learning(family, arm, seed):
    """One learning arm on one family's stream from one pre-trained seed. Writes the episode log and the final model."""
    path = run_path(family, arm, seed)
    if os.path.exists(path):
        return "skipped"
    torch.set_num_threads(1)
    t0 = time.time()
    senv = StreamEnv(family, fallback=(arm == "fallback"))
    venv = DummyVecEnv([lambda: senv])
    cls = ReplayPPO if arm == "replay" else PPO
    model = cls.load(pretrained(seed), env=venv, device="cpu", custom_objects=dict(ONLINE_KW))
    model.set_random_seed(seed * 100 + TEST_FAMILIES.index(family))
    if arm == "replay":
        X = replay_states()
        model.set_teacher(X, teacher_means(seed, X))
    w0 = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()
    model.learn(total_timesteps=10**7, callback=StopAtStreamEnd(senv), reset_num_timesteps=True)
    w1 = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach()
    model.save(os.path.join(MODELS, f"{family}_{arm}_s{seed}.zip"),
               exclude=["_rs", "_rt", "_rng", "distill_loss"])          # replay buffers are not part of the policy
    df = pd.DataFrame(senv.log)
    df.insert(0, "family", family); df.insert(1, "arm", arm); df.insert(2, "seed", seed)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    meta = {"episodes": len(df), "env_steps": int(df.steps.sum()), "wall_s": round(time.time() - t0, 1),
            "weight_change_l2": round(float((w1 - w0).norm()), 4), "any_nan_weight": bool(torch.isnan(w1).any())}
    if arm == "replay":
        meta["distill_loss_first_last"] = [round(model.distill_loss[0], 5), round(model.distill_loss[-1], 5)] if model.distill_loss else None
    reg_put(f"run_{family}_{arm}_s{seed}", meta)
    return meta


def run_fixed(family, arm, seed=None):
    """Frozen PPO (deterministic) or DWA on the same stream, no learning."""
    path = run_path(family, arm, seed if seed is not None else "x")
    if os.path.exists(path):
        return "skipped"
    torch.set_num_threads(1)
    model = PPO.load(pretrained(seed), device="cpu") if arm == "frozen" else None
    rows = []
    for i, s in enumerate(STREAM_SEEDS):
        env = RoverEnv(families=(family,), seed=s)
        obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
        ctl = DWA(env.R, **dwa_params()) if arm == "dwa" else None
        term = trunc = False
        while not (term or trunc):
            if arm == "frozen":
                a, _ = model.predict(obs, deterministic=True)
            else:
                scan = obs[:env.R.n_beams].astype(float) * env.R.range_max
                dist, bearing = env.goal_vector()
                a = env.action_from_command(*ctl.act(scan, dist, bearing, env.v, env.w))
            obs, _, term, trunc, info = env.step(a)
        rows.append({"episode": i, "layout_seed": s, "outcome": outcome_of(info), "steps": info["t"], "fallback_steps": 0})
    df = pd.DataFrame(rows)
    df.insert(0, "family", family); df.insert(1, "arm", arm); df.insert(2, "seed", seed if seed is not None else -1)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return {"episodes": len(df)}


def job(args):
    """Pool worker: ('learn', family, arm, seed) or ('fixed', family, arm, seed)."""
    kind, family, arm, seed = args
    try:
        return (args, run_learning(family, arm, seed) if kind == "learn" else run_fixed(family, arm, seed))
    except Exception as e:                       # report and keep the other runs going
        return (args, f"ERROR {type(e).__name__}: {e}")
