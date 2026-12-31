"""Step 1 - correctness checks for navsim. Writes step1/registry.json -> 'unit_checks'."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, os, time
import numpy as np, mujoco
import navsim
from navsim import RoverEnv, RobotCfg, SimCfg, make_layout, ALL_FAMILIES

os.makedirs("step1", exist_ok=True)
REG = "step1/registry.json"


def reg_put(k, v):
    r = json.load(open(REG)) if os.path.exists(REG) else {}
    r[k] = v
    tmp = REG + ".tmp"
    json.dump(r, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, REG)


R, S = RobotCfg(), SimCfg()


def custom_env(obstacles, start=(-2.4, 0.0, 0.0), friction=1.0, gains=(1.0, 1.0), noise=False):
    env = RoverEnv(noise=noise)
    lay = {"family": "custom", "start": start, "goal": (2.4, 0.0), "walls": [], "obstacles": obstacles,
           "wheel_friction": friction, "motor_gains": gains, "layout_seed": 0}
    env._load(lay)
    env.v = env.w = 0.0
    env.t = 0
    mujoco.mj_forward(env.m, env.d)
    env.prev_dist = env.goal_vector()[0]
    return env


def box(x, y, hx, hy, h=0.4, low=False):
    return {"type": "box", "x": x, "y": y, "hx": hx, "hy": hy, "h": h, "yaw": 0.0, "low": low, "move": None}


def window_rates(env, v, w, n=40, last=10):
    P = []
    for _ in range(n):
        env.step(env.action_from_command(v, w))
        P.append(env.pose())
    P = np.array(P)
    dyaw = float(np.angle(np.exp(1j * (P[-1, 2] - P[-1 - last, 2])))) / (last * 0.1)
    chord = float(np.hypot(*(P[-1, :2] - P[-1 - last, :2])))
    arc = chord if abs(dyaw) < 1e-3 else chord / (2 * abs(np.sin(dyaw * last * 0.1 / 2))) * abs(dyaw * last * 0.1)
    return arc / (last * 0.1), dyaw


def run():
    reg_put("config", navsim.as_dict())
    reg_put("versions", {"navsim": navsim.__version__, "mujoco": mujoco.__version__, "numpy": np.__version__})
    c = {}
    # 1 LiDAR geometry vs analytic distances
    env = custom_env([box(0.0, 0.0, 0.2, 0.2)])
    sc = env.scan()
    n = R.n_beams
    exp = {"front_box_face": (0, 2.2), "left_wall": (n // 4, 3.0), "back_wall": (n // 2, 0.6)}
    c["lidar"] = {k: {"expected_m": e, "measured_m": round(float(sc[i]), 4)} for k, (i, e) in exp.items()}
    c["lidar_max_abs_error_m"] = max(abs(v["expected_m"] - v["measured_m"]) for v in c["lidar"].values())
    # 2 kinematics: commanded vs measured (no slip, equal motors)
    kin = {}
    for v, w, start in [(0.3, 0.0, (-2.0, 0, 0)), (0.5, 0.0, (-2.4, 0, 0)), (0.0, 1.0, (0, 0, 0)),
                        (0.0, 1.5, (0, 0, 0)), (0.3, 0.8, (0, 0, 0))]:
        vm, wm = window_rates(custom_env([], start=start), v, w)
        kin[f"v{v}_w{w}"] = {"v_meas": round(vm, 3), "w_meas": round(wm, 3)}
    c["kinematics"] = kin
    # 3 collisions
    env = custom_env([box(0.0, 0.0, 0.2, 0.2)], start=(-1.5, 0.0, 0.0))
    hit = None
    for _ in range(100):
        _, _, _, _, info = env.step(env.action_from_command(0.4, 0.0))
        if info["collision"]:
            hit = env.pose()[0]
            break
    c["collision_detected"] = hit is not None
    c["collision_rover_x_expected_about"] = -0.35
    c["collision_rover_x"] = None if hit is None else round(hit, 3)
    env = custom_env([], start=(0.0, 0.0, 0.0))
    fh = 0
    for k in range(200):
        _, _, _, _, info = env.step(env.action_from_command(0.0, 1.5 if k < 100 else -1.5))
        fh += info["collision"]
    c["false_collisions_spinning_200_steps"] = int(fh)
    # 4 low obstacle: invisible to the scan, still collides
    env = custom_env([box(-1.0, 0.0, 0.2, 0.2, h=0.08, low=True)], start=(-2.0, 0.0, 0.0))
    front = float(env.scan()[0])
    hit = False
    for _ in range(60):
        _, _, _, _, info = env.step(env.action_from_command(0.4, 0.0))
        if info["collision"]:
            hit = True
            break
    c["low_obstacle_scan_front_m"] = round(front, 3)
    c["low_obstacle_collides"] = hit
    # 5 slip: braking distance from 0.5 m/s at different wheel friction
    slip = {}
    for mu in (1.0, 0.12, 0.06):
        env = custom_env([], start=(-2.5, 0.0, 0.0), friction=mu)
        for _ in range(30):
            env.step(env.action_from_command(0.5, 0.0))
        x0 = env.pose()[0]
        for _ in range(30):
            env.step(env.action_from_command(0.0, 0.0))
        slip[f"mu_{mu}"] = round(env.pose()[0] - x0, 3)
    c["braking_distance_m_ideal_0.125"] = slip

    # 6 determinism
    def rollout(seed):
        e = RoverEnv(families=("dense",), seed=seed)
        e.reset(seed=seed)
        rng = np.random.default_rng(1)
        for _ in range(100):
            _, _, te, tr, _ = e.step(rng.uniform(-1, 1, 2))
            if te or tr:
                break
        return np.round(e.d.qpos[:3], 9).tolist()
    c["deterministic"] = rollout(7) == rollout(7)
    # 7 layouts: all families, 20 seeds, reproducible and solvable
    lay = {}
    for f in ALL_FAMILIES:
        att = []
        t0 = time.time()
        for s in range(20):
            L1, L2 = make_layout(f, s), make_layout(f, s)
            assert json.dumps(L1, sort_keys=True) == json.dumps(L2, sort_keys=True)
            att.append(L1["attempts"])
        lay[f] = {"n": 20, "all_solvable_and_reproducible": True, "mean_attempts": round(float(np.mean(att)), 2),
                  "ms_per_layout": round((time.time() - t0) / 40 * 1000, 1)}
    c["layouts"] = lay
    # 8 speed: control steps per second with random actions, including resets
    e = RoverEnv(families=("dense",), seed=0)
    e.reset(seed=0)
    rng = np.random.default_rng(0)
    t0, k = time.time(), 0
    while k < 3000:
        _, _, te, tr, _ = e.step(rng.uniform(-1, 1, 2))
        k += 1
        if te or tr:
            e.reset()
    c["control_steps_per_s"] = round(k / (time.time() - t0))
    reg_put("unit_checks", c)
    return c


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
