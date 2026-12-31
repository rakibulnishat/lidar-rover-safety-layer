"""Watch the simulated robot drive in the MuJoCo window (needs a computer with a display).
    python paper/scripts/watch_robot.py --family deadend --layout 6002 --seed 0 [--layer] [--no-window]
--layer turns the safety layer on; it compiles a small C file, so it needs gcc (Linux or macOS)."""
import argparse, os, sys, time
sys.path[:0] = [os.getcwd()]
import mujoco
from stable_baselines3 import PPO
from navsim import RoverEnv, ALL_FAMILIES
p = argparse.ArgumentParser(); p.add_argument("--family", default="deadend", choices=ALL_FAMILIES); p.add_argument("--layout", type=int, default=6002)
p.add_argument("--seed", type=int, default=0); p.add_argument("--layer", action="store_true"); p.add_argument("--no-window", action="store_true"); a = p.parse_args()
model = PPO.load(f"step2/ppo_seed{a.seed}_2000k.zip", device="cpu")
env = RoverEnv(families=(a.family,), seed=a.layout); obs, _ = env.reset(seed=a.layout, options={"family": a.family, "layout_seed": a.layout})
layer = None
if a.layer:
    import step5; layer = step5.Layer(env, a.layout, "v2")
win = None
if not a.no_window:
    import mujoco.viewer; win = mujoco.viewer.launch_passive(env.m, env.d)
done = False
while not done and (win is None or win.is_running()):
    t = time.time(); near = False
    if layer:
        near, act, _ = layer.command(obs)
    if not near:
        act, _ = model.predict(obs, deterministic=True)
    obs, _, term, trunc, info = env.step(act); done = term or trunc
    if layer:
        layer.after_step()
    if win:
        win.sync(); time.sleep(max(0, .1 - (time.time() - t)))
print(a.family, a.layout, "reached the goal" if info["success"] else "crashed" if info["collision"] else "timed out", f"after {info['t'] / 10:.1f} s")
