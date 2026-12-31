"""Step 6 - three extra tests (see step6/DESIGN.md): a stop-and-turn layer as a simple baseline, robots that differ from the
simulated one, and learning without the takeover penalty.

  FastEnv        RoverEnv with the physics loop in C (identical results, checked), command delay and a true acceleration limit
  StopTurnLayer  the simple rule: stop and turn toward the open side until the front is clear
Resumable by run: a finished run (its episode CSV) is skipped. Runs from the folder that holds step1 ... step5.
"""
import ctypes, glob, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import replace
import numpy as np
import pandas as pd
import mujoco
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from navsim import RoverEnv, RobotCfg, TEST_FAMILIES
import step3_online as S3
import step4 as S4
import step5 as S5

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "step6"
RUNS, MODELS, REG = f"{OUT}/runs", f"{OUT}/models", f"{OUT}/registry.json"
for d in (RUNS, MODELS):
    os.makedirs(d, exist_ok=True)
STREAM = list(range(8000, 9000))
SETS = {"base": list(range(8500, 8700)), "rest": list(range(8700, 9000)), "sens": list(range(8500, 8550)), "val": list(range(5200, 5240)), "stream": STREAM}
HALF_ANGLES = (30, 60, 90)
N = RobotCfg()
_size = lambda k: replace(N, chassis_hx=N.chassis_hx * k, chassis_hy=N.chassis_hy * k, wheel_track=N.wheel_track * k, wheel_x=N.wheel_x * k, radius=N.radius * k)
# condition -> (robot, command delay in control steps, true acceleration limit or None = as the planner assumes)
CONDITIONS = {"nominal": (N, 0, None), "small": (_size(0.8), 0, None), "large": (_size(1.2), 0, None),
              "noisy": (replace(N, noise_std=0.03, dropout=0.05), 0, None), "delay100": (N, 1, None), "delay200": (N, 2, None),
              "heavy": (replace(N, chassis_mass=4.0), 0, None), "weak": (N, 0, 0.5)}


def reg_put(k, v):
    r = json.load(open(REG)) if os.path.exists(REG) else {}
    r[k] = v
    tmp = f"{REG}.{os.getpid()}.tmp"
    json.dump(r, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, REG)


def _lib():
    so, src = os.path.join(HERE, "substep.so"), os.path.join(HERE, "substep.c")
    pkg = os.path.dirname(mujoco.__file__)
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        lib = sorted(glob.glob(os.path.join(pkg, "libmujoco*")))[0]
        tmp = f"{so}.{os.getpid()}"
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-I", os.path.join(pkg, "include"), "-o", tmp, src, lib, f"-Wl,-rpath,{pkg}"], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.substeps.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
    lib.substeps.restype = ctypes.c_int
    return lib


_LIB = _lib()


class FastEnv(RoverEnv):
    """RoverEnv plus a command delay and a true acceleration limit that controllers may not know about."""

    def __init__(self, family, robot=N, delay=0, a_true=None, seed=0):
        super().__init__(families=(family,), robot=robot, seed=seed)
        self.delay, self.a_true = delay, robot.a_max if a_true is None else a_true

    def reset(self, seed=None, options=None):
        self.queue = [(0.0, 0.0)] * self.delay
        return super().reset(seed, options)

    def _load(self, layout):
        super()._load(layout)
        self._rb, self._hz = self.robot_geoms.astype(np.uint8).tobytes(), self.hazard_geoms.astype(np.uint8).tobytes()

    def step(self, action):
        R, S = self.R, self.S
        cmd = self.command_from_action(action)
        if self.delay:
            self.queue.append(cmd)
            cmd = self.queue.pop(0)
        v_cmd, w_cmd = cmd
        dt = S.timestep * S.substeps
        self.v = float(np.clip(v_cmd, self.v - self.a_true * dt, self.v + self.a_true * dt))
        self.w = float(np.clip(w_cmd, self.w - R.alpha_max * dt, self.w + R.alpha_max * dt))
        vl = (self.v - self.w * R.wheel_track / 2) / R.wheel_radius
        vr = (self.v + self.w * R.wheel_track / 2) / R.wheel_radius
        self.d.ctrl[:] = np.array([vl, vr]) * self.gains
        collision = False
        if self.movers:
            for _ in range(S.substeps):
                self._move_obstacles()
                mujoco.mj_step(self.m, self.d)
                if self._collided():
                    collision = True
                    break
        else:
            collision = bool(_LIB.substeps(self.m._address, self.d._address, S.substeps, self._rb, self._hz))
        self.t += 1
        dist, _ = self.goal_vector()
        success = (not collision) and dist < S.goal_tol
        reward = S.r_progress * (self.prev_dist - dist) + S.r_time + S.r_collision * collision + S.r_goal * success
        self.prev_dist = dist
        terminated = collision or success
        truncated = (not terminated) and self.t >= S.max_steps
        scan = self.scan()
        return self._obs(scan), float(reward), terminated, truncated, {"collision": collision, "success": success, "dist": dist, "t": self.t}


class StopTurnLayer(S5.Layer):
    """Same sensing and trigger distances as layer v2; the takeover is 'stop and turn toward the open side until the front is clear'."""

    def __init__(self, env, layout_seed, half_angle):
        super().__init__(env, layout_seed, "v2")
        a = (env.angles + np.pi) % (2 * np.pi) - np.pi
        self.front = np.abs(a) <= np.radians(half_angle) + 1e-9
        self.left, self.right, self.dir = a > 0, a < 0, 0.0

    def command(self, obs):
        scan, lidar = self.scan(obs)
        trig = S4.TRIGGER_CAUTIOUS if self.sense.cautious else S4.TRIGGER
        near = bool(scan[self.front].min() < trig)
        if not near:
            self.dir = 0.0
            return False, None, False
        if self.dir == 0.0:
            self.dir = 1.0 if scan[self.left].mean() >= scan[self.right].mean() else -1.0
        return True, self.env.action_from_command(0.0, self.dir * self.env.R.w_max), bool(lidar[self.front].min() >= trig)


def half_angle():
    return json.load(open(REG))["stop_turn"]["half_angle"]


def drive(model, family, seeds, layer=None, cond="nominal", angle=None):
    """Frozen policy through fixed layouts. layer: None, 'planner' or 'stopturn'."""
    robot, delay, a_true = CONDITIONS[cond]
    rows = []
    for s in seeds:
        env = FastEnv(family, robot, delay, a_true, seed=s)
        obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
        L = S5.Layer(env, s, "v2") if layer == "planner" else StopTurnLayer(env, s, angle) if layer == "stopturn" else None
        fb = only_n = 0
        term = trunc = False
        while not (term or trunc):
            near, a, only = L.command(obs) if L else (False, None, False)
            if near:
                fb += 1
                only_n += only
            else:
                a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            if L:
                L.after_step()
        rows.append({"layout_seed": s, "outcome": S3.outcome_of(info), "steps": info["t"], "fallback_steps": fb, "ring_only_takeovers": only_n, "cautious": L.cautious if L else False})
    return pd.DataFrame(rows)


class Stream6(S5.StreamEnv5):
    """Step 5's learning stream on FastEnv; the takeover penalty is a setting."""

    def __init__(self, family, seeds, penalty):
        super().__init__(family, seeds, "v2")
        self.env, self.penalty = FastEnv(family), penalty

    def step(self, action):
        S3.FALLBACK_PENALTY = self.penalty        # read by StreamEnv5.step in this process
        return super().step(action)


def _save(path, df, **cols):
    for i, (k, v) in enumerate(cols.items()):
        df.insert(i, k, v)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def job(a):
    """Pool worker. a = dict(kind='frozen'|'learn', ...)."""
    torch.set_num_threads(1)
    t0 = time.time()
    try:
        if a["kind"] == "frozen":
            path = f"{RUNS}/{a['set']}_{a['cond']}_{a['layer']}{a.get('angle', '')}_{a['family']}_s{a['seed']}.csv"
            if os.path.exists(path):
                return a, "skipped"
            ang = a.get("angle") or (half_angle() if a["layer"] == "stopturn" else None)
            df = drive(PPO.load(S3.pretrained(a["seed"]), device="cpu"), a["family"], SETS[a["set"]], None if a["layer"] == "none" else a["layer"], a["cond"], ang)
            _save(path, df, set=a["set"], cond=a["cond"], layer=a["layer"], angle=ang, family=a["family"], seed=a["seed"])
            return a, {"episodes": len(df), "wall_s": round(time.time() - t0, 1)}
        arm = "learn_penalty" if a["penalty"] else "learn_nopenalty"
        path = f"{RUNS}/{arm}_{a['family']}_s{a['seed']}.csv"
        if os.path.exists(path):
            return a, "skipped"
        senv = Stream6(a["family"], STREAM, a["penalty"])
        model = PPO.load(S3.pretrained(a["seed"]), env=DummyVecEnv([lambda: senv]), device="cpu", custom_objects=S4.online_kw(1e-4))
        model.set_random_seed(a["seed"] * 100 + TEST_FAMILIES.index(a["family"]))
        vec = lambda: torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()
        w0 = vec()
        model.learn(total_timesteps=10 ** 8, callback=S3.StopAtStreamEnd(senv), reset_num_timesteps=True)
        w1 = vec()
        model.save(f"{MODELS}/{arm}_{a['family']}_s{a['seed']}.zip")
        df = pd.DataFrame(senv.log)
        meta = {"episodes": len(df), "env_steps": int(df.steps.sum()), "wall_s": round(time.time() - t0, 1), "penalty": a["penalty"],
                "weight_change_l2": round(float((w1 - w0).norm()), 4), "any_nan_weight": bool(torch.isnan(w1).any())}
        json.dump(meta, open(path[:-4] + ".json", "w"))
        _save(path, df, arm=arm, family=a["family"], seed=a["seed"])
        return a, meta
    except Exception as e:
        return a, f"ERROR {type(e).__name__}: {e}"


def jobs(stage):
    F, P = TEST_FAMILIES, range(10)
    fr = lambda **k: dict(kind="frozen", **k)
    if stage == "tune":
        return [fr(set="val", cond="nominal", layer="stopturn", angle=h, family=f, seed=p) for h in HALF_ANGLES for p in (0, 1) for f in F]
    if stage == "base":
        return [fr(set="base", cond="nominal", layer=l, family=f, seed=p, **({"angle": h} if h else {})) for p in P for f in F
                for l, h in (("none", None), ("planner", None), ("stopturn", 30), ("stopturn", 60))]
    if stage == "sens":
        return [fr(set="sens", cond=c, layer=l, family=f, seed=p) for p in P for c in CONDITIONS if c != "nominal" for f in F for l in ("none", "planner")]
    if stage == "learn":
        return [fr(set="rest", cond="nominal", layer="planner", family=f, seed=p) for p in P for f in ("corridor", "deadend")] + \
               [dict(kind="learn", penalty=q, family=f, seed=p) for p in P for f in ("corridor", "deadend") for q in (0.0, -0.1)]


def run(stage, procs=2):
    import multiprocessing as mp
    J, t0, bad = jobs(stage), time.time(), 0
    with mp.get_context("spawn").Pool(procs) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(job, J)):
            bad += isinstance(r, str) and r.startswith("ERROR")
            if isinstance(r, str) and r != "skipped" or i % max(1, len(J) // 20) == 0 or a["kind"] == "learn":
                print(f"{i + 1}/{len(J)} {round((time.time() - t0) / 60, 1)} min", {k: v for k, v in a.items() if k != "kind"}, r, flush=True)
    print(stage, "finished:", len(J), "jobs,", bad, "errors", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
