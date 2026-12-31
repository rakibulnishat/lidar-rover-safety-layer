"""Step 5 - does learning add anything once the safety layer is on, and which part of the layer does the work?

Builds on step3_online.py and step4.py. New here:
  FastDWA        same planner as navsim.DWA, with the nearest-point search in C (checked to give identical runs)
  NoisySense     safety layer sensing with noise on the slip detector's two speeds, and switches for its parts
  StreamEnv5     the learning stream with a configurable layer: 'v1', 'ring', 'slip' or 'v2'
Layer configurations
  v1    LiDAR only, DWA takes over under 0.35 m (Step 3's fallback)
  ring  v1 + low range ring
  slip  v1 + slip detector (cautious mode: takeover at 0.60 m, DWA plans with half the deceleration)
  v2    ring + slip
Resumable by run: a finished run (its episode CSV) is skipped.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctypes, json, os, subprocess, time
from collections import deque
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from navsim import RoverEnv, DWA, TEST_FAMILIES
import step3_online as S3
import step4 as S4

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "step5"
RUNS, MODELS, RETEST = (os.path.join(OUT, d) for d in ("runs", "models", "retest"))
REG = os.path.join(OUT, "registry.json")
for d in (RUNS, MODELS, RETEST):
    os.makedirs(d, exist_ok=True)
LONG_SEEDS = list(range(6000, 7000))      # Step 4's long-stream layouts: no safety layer was ever run or tuned on them
SETS = {"long": LONG_SEEDS,                        # learning streams
        "split": LONG_SEEDS[:150] + LONG_SEEDS[500:],  # frozen policies do not change, so layouts 6150-6499 are not needed
        "part": LONG_SEEDS[:150]}                  # part-by-part comparison
RETEST_SEEDS = list(range(7000, 7100))    # fresh layouts for the exploration-free comparison
LAYERS = {"v1": (False, False), "ring": (True, False), "slip": (False, True), "v2": (True, True)}   # (ring, slip)

# slip-detector noise (my picks, to be replaced by measured values once the robot exists)
ENC_STD = 0.01        # m/s, wheel-encoder speed, white
BODY_STD = 0.03       # m/s, body-speed estimate, white
BODY_SCALE_STD = 0.05 # per-episode scale error of the body-speed estimate
DETECTOR = {"min_speed": 0.0, "signed": False, "min_diff": 0.0}    # Step 4's detector; set by the validation check, see registry


def reg_put(k, v):
    r = json.load(open(REG)) if os.path.exists(REG) else {}
    r[k] = v
    tmp = f"{REG}.{os.getpid()}.tmp"
    json.dump(r, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, REG)


def detector():
    """Detector settings chosen on validation layouts (registry), else Step 4's."""
    if os.path.exists(REG):
        r = json.load(open(REG))
        if "slip_detector" in r:
            return r["slip_detector"]["settings"]
    return dict(DETECTOR)


# ------------------------------------------------------------------ fast planner
def _lib():
    so = os.path.join(HERE, "fastdwa.so")
    src = os.path.join(HERE, "fastdwa.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        tmp = f"{so}.{os.getpid()}"
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", tmp, src], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    dp = np.ctypeslib.ndpointer(np.float64, flags="C")
    lp = np.ctypeslib.ndpointer(np.int64, flags="C")
    lib.nearest_idx.argtypes = [dp, dp, ctypes.c_int, dp, dp, ctypes.c_int, dp, lp]
    lib.nearest_idx.restype = None
    return lib


_LIB = _lib()


class FastDWA(DWA):
    def act(self, scan, goal_dist, goal_bearing, v, w):
        R = self.R
        if goal_dist < self.best_dist - self.stuck_eps:
            self.best_dist, self.since_best = goal_dist, 0
        else:
            self.since_best += 1
        if self.escape_left == 0 and self.since_best >= self.stuck_steps:
            self.escape_left, self.since_best = self.escape_steps, 0
            self.best_dist, self.n_escapes = goal_dist, self.n_escapes + 1
        escaping = self.escape_left > 0
        if escaping:
            self.escape_left -= 1
        V, W, X, Y, th = self._arcs(v, w)
        hit = scan < R.range_max - 1e-3
        px, py = scan[hit] * np.cos(self.angles[hit]), scan[hit] * np.sin(self.angles[hit])
        if px.size:
            Xc, Yc = np.ascontiguousarray(X).ravel(), np.ascontiguousarray(Y).ravel()
            best, idx = np.empty(Xc.size), np.empty(Xc.size, np.int64)
            _LIB.nearest_idx(Xc, Yc, Xc.size, px, py, px.size, best, idx)
            clear_t = np.hypot(Xc - px[idx], Yc - py[idx]).reshape(X.shape) - (R.radius + self.margin)
        else:
            clear_t = np.full(X.shape, R.range_max)
        now = clear_t[:, 0]
        blocked = clear_t[:, 1:] <= 0
        any_block = blocked.any(1)
        first = np.where(any_block, (np.argmax(blocked, axis=1) + 1) * self.sim_dt, np.inf)
        with np.errstate(invalid="ignore"):
            dist_before = np.where(any_block, V * first, np.inf)
        can_stop = V ** 2 / (2 * R.a_max) < dist_before - 0.02
        moving_away = (now <= 0) & (np.diff(clear_t, axis=1).min(1) >= -1e-3) & (clear_t[:, -1] > now + 1e-3)
        admissible = ((now > 0) & can_stop) | moving_away
        if not admissible.any():
            if self.rot_dir == 0.0:
                left = scan[(self.angles > 0) & (self.angles < np.pi)].mean()
                right = scan[self.angles > np.pi].mean()
                self.rot_dir = 1.0 if left >= right else -1.0
                self.n_rotate_recoveries += 1
            return 0.0, self.rot_dir * R.w_max
        self.rot_dir = 0.0
        clearance = clear_t.min(1)
        gx, gy = goal_dist * np.cos(goal_bearing), goal_dist * np.sin(goal_bearing)
        d_end = np.hypot(gx - X[:, -1], gy - Y[:, -1])
        progress = (goal_dist - d_end) / (R.v_max * self.horizon)
        err = np.arctan2(gy - Y[:, -1], gx - X[:, -1]) - th[:, -1]
        heading = 1 - np.abs((err + np.pi) % (2 * np.pi) - np.pi) / np.pi
        clear = np.clip(clearance, 0, self.cap) / self.cap
        vel = V / R.v_max
        if escaping:
            open_end = np.clip(clear_t[:, -1], 0, R.range_max) / R.range_max
            score = 1.0 * open_end + 0.5 * clear + 0.3 * vel + 0.1 * heading
        else:
            score = self.wg * progress + self.wh * heading + self.wc * clear + self.wv * vel
        score[~admissible] = -np.inf
        k = int(np.argmax(score))
        return float(V[k]), float(W[k])


# ------------------------------------------------------------------ sensing with noise
class NoisySense(S4.SafetySense):
    """Step 4's ring and slip detector, with noise on both speeds. noise=False gives Step 4's detector back."""

    def __init__(self, env, layout_seed, noise=True, det=None):
        super().__init__(env, layout_seed)
        self.nrng = np.random.default_rng([layout_seed, 888])
        self.noisy = noise
        self.scale = 1.0 + (self.nrng.normal(0, BODY_SCALE_STD) if noise else 0.0)
        self.det = det if det is not None else detector()

    def update_slip(self):
        e, R = self.env, self.env.R
        _, _, yaw = e.pose()
        vb = float(e.d.qvel[0] * np.cos(yaw) + e.d.qvel[1] * np.sin(yaw))
        vw = float((e.d.qvel[self.dof_l] + e.d.qvel[self.dof_r]) / 2 * R.wheel_radius)
        if self.noisy:
            vb = vb * self.scale + self.nrng.normal(0, BODY_STD)
            vw = vw + self.nrng.normal(0, ENC_STD)
        self.hist.append((vw, vb))
        if len(self.hist) == S4.SLIP_WINDOW:
            a = np.array(self.hist)
            if self.det["signed"]:
                num, den = abs((a[:, 0] - a[:, 1]).sum()), max(abs(a[:, 0].sum()), 0.05 * len(a))
            else:
                num, den = np.abs(a[:, 0] - a[:, 1]).sum(), np.maximum(np.abs(a[:, 0]), 0.05).sum()
            self.slip_ratio = float(num / den)
            if self.slip_ratio > S4.SLIP_THRESH and abs(a[:, 0].mean()) >= self.det["min_speed"] \
                    and abs((a[:, 0] - a[:, 1]).mean()) >= self.det.get("min_diff", 0.0):
                self.cautious = True
        return self.cautious


class Layer:
    """The safety layer for one episode: decides whether DWA takes over, and with which command."""

    def __init__(self, env, layout_seed, kind, noise=True, det=None):
        self.env, (self.ring, self.slip) = env, LAYERS[kind]
        self.dwa = FastDWA(env.R, **PARAMS)
        self.sense = NoisySense(env, layout_seed, noise, det)
        self.R_slow = replace(env.R, a_max=env.R.a_max / 2)
        self.n = env.R.n_beams

    def scan(self, obs):
        lidar = obs[:self.n].astype(float) * self.env.R.range_max
        return (self.sense.merged_scan(lidar)[0] if self.ring else lidar), lidar

    def command(self, obs):
        """(take over?, action, seen by the ring only?)"""
        scan, lidar = self.scan(obs)
        trig = S4.TRIGGER
        if self.slip and self.sense.cautious:
            trig, self.dwa.R = S4.TRIGGER_CAUTIOUS, self.R_slow
        dist, bearing = self.env.goal_vector()
        a = self.env.action_from_command(*self.dwa.act(scan, dist, bearing, self.env.v, self.env.w))
        near = scan.min() < trig
        return near, a, bool(near and lidar.min() >= trig)

    def after_step(self):
        if self.slip:
            self.sense.update_slip()

    @property
    def cautious(self):
        return bool(self.slip and self.sense.cautious)


PARAMS = S3.dwa_params()


class StreamEnv5(S3.StreamEnv):
    """Learning stream with a configurable safety layer (penalty for takeovers as in Step 3)."""

    def __init__(self, family, layout_seeds, kind, noise=True):
        super().__init__(family, layout_seeds, fallback=False)
        self.kind, self.noise, self.det = kind, noise, detector()

    def reset(self, seed=None, options=None):
        obs, info = super().reset()
        self.layer = Layer(self.env, self.seeds[self.idx], self.kind, self.noise, self.det)
        self.ring_only = 0
        return obs, info

    def step(self, action):
        near, a, only = self.layer.command(self.obs)
        if near:
            action = a
        obs, r, term, trunc, info = self.env.step(action)
        self.layer.after_step()
        if near:
            r += S3.FALLBACK_PENALTY
            self.fb_steps += 1
            self.ring_only += only
        self.obs, self.ret = obs, self.ret + r
        if (term or trunc) and not self.exhausted:
            self.log.append({"episode": self.idx, "layout_seed": self.seeds[self.idx], "outcome": S3.outcome_of(info),
                             "steps": info["t"], "fallback_steps": self.fb_steps, "ring_only_takeovers": self.ring_only,
                             "cautious": self.layer.cautious, "ep_return": round(self.ret, 3)})
        return obs, r, term, trunc, info


# ------------------------------------------------------------------ runs
def drive(model, family, seeds, kind, noise=True, det=None):
    """Deterministic policy (or DWA alone when model is None) through fixed layouts with layer `kind` (None = no layer)."""
    rows = []
    for i, s in enumerate(seeds):
        env = RoverEnv(families=(family,), seed=s)
        obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
        layer = Layer(env, s, kind, noise, det) if kind else None
        fb = only_n = 0
        term = trunc = False
        while not (term or trunc):
            near, a, only = layer.command(obs) if layer else (False, None, False)
            if model is not None and not near:
                a, _ = model.predict(obs, deterministic=True)
            elif model is not None:
                fb += 1
                only_n += only
            obs, _, term, trunc, info = env.step(a)
            if layer:
                layer.after_step()
        rows.append({"episode": i, "layout_seed": s, "outcome": S3.outcome_of(info), "steps": info["t"], "fallback_steps": fb,
                     "ring_only_takeovers": only_n, "cautious": layer.cautious if layer else False})
    return pd.DataFrame(rows)


def _save(path, df, family, arm, seed):
    df.insert(0, "family", family); df.insert(1, "arm", arm); df.insert(2, "seed", seed)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def job(args):
    """Pool worker. ('frozen'|'dwa'|'learn', family, layer kind, seed, layout set name) |
    ('retest', family, source, seed, None) with source in frozen, online, online_v2 (all driven with v2 on)."""
    what, family, kind, seed, n = args
    torch.set_num_threads(1)
    t0 = time.time()
    try:
        if what == "retest":
            path = os.path.join(RETEST, f"{family}_{kind}_s{seed}.csv")
            if os.path.exists(path):
                return args, "skipped"
            src = {"frozen": S3.pretrained(seed), "online": f"step4/models/long_{family}_online_s{seed}.zip",
                   "online_v2": os.path.join(MODELS, f"{family}_online_v2_s{seed}.zip")}[kind]
            df = drive(PPO.load(src, device="cpu"), family, RETEST_SEEDS, "v2")
            _save(path, df, family, kind, seed)
            return args, {"episodes": len(df), "wall_s": round(time.time() - t0, 1)}
        seeds = SETS[n]
        arm = f"{ {'frozen': 'frozen', 'dwa': 'dwa', 'learn': 'online'}[what] }_{kind}"
        path = os.path.join(RUNS, f"{family}_{arm}_s{'x' if seed is None else seed}.csv")
        if os.path.exists(path):
            return args, "skipped"
        if what in ("frozen", "dwa"):
            df = drive(PPO.load(S3.pretrained(seed), device="cpu") if what == "frozen" else None, family, seeds, kind)
            df["episode"] = df.layout_seed - LONG_SEEDS[0]            # position in the 1,000-layout stream
            _save(path, df, family, arm, -1 if seed is None else seed)
            return args, {"episodes": len(df), "wall_s": round(time.time() - t0, 1)}
        senv = StreamEnv5(family, seeds, kind)
        model = PPO.load(S3.pretrained(seed), env=DummyVecEnv([lambda: senv]), device="cpu", custom_objects=S4.online_kw(1e-4))
        model.set_random_seed(seed * 100 + TEST_FAMILIES.index(family))
        w0 = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()
        model.learn(total_timesteps=10 ** 8, callback=S3.StopAtStreamEnd(senv), reset_num_timesteps=True)
        w1 = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach()
        model.save(os.path.join(MODELS, f"{family}_{arm}_s{seed}.zip"))
        df = pd.DataFrame(senv.log)
        _save(path, df, family, arm, seed)
        meta = {"episodes": len(df), "env_steps": int(df.steps.sum()), "wall_s": round(time.time() - t0, 1),
                "weight_change_l2": round(float((w1 - w0).norm()), 4), "any_nan_weight": bool(torch.isnan(w1).any())}
        json.dump(meta, open(path[:-4] + ".json", "w"))
        return args, meta
    except Exception as e:
        return args, f"ERROR {type(e).__name__}: {e}"
