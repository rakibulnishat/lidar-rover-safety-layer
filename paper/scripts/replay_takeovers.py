"""How far below the takeover distance is the nearest reading when the planner takes over at speed? (Section 3.9 of the paper)
Replays policies 0, 3 and 7 with the safety layer in clutter, corridors and dead ends, layouts 8500-8511, and writes one row per
takeover that the LiDAR triggered at the ordinary distance of 0.35 m. Takeovers in the first step of a run and in cautious mode
are left out. Run from the top folder (about 1 minute):   python paper/scripts/replay_takeovers.py"""
import os, sys
sys.path.insert(0, os.getcwd())
import pandas as pd
import torch
from stable_baselines3 import PPO
import step3_online as S3, step5 as S5, step6 as S6
OUT = "step7/takeovers.csv"


def main():
    torch.set_num_threads(1); rows = []
    for seed in (0, 3, 7):
        model = PPO.load(S3.pretrained(seed), device="cpu")
        for family in ("clutter", "corridor", "deadend"):
            for s in range(8500, 8512):
                env = S6.FastEnv(family, seed=s); obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
                layer = S5.Layer(env, s, "v2"); before = end = cut = False; step = 0
                while not (end or cut):
                    near, a, _ = layer.command(obs); reading = float(obs[:72].min() * 3.5)
                    if near and not before and step and not layer.sense.cautious and reading < 0.35:
                        rows.append({"seed": seed, "family": family, "layout_seed": s, "step": step, "nearest_lidar_m": round(reading, 4), "speed_mps": round(float(env.v), 3)})
                    before = near; step += 1
                    if not near:
                        a, _ = model.predict(obs, deterministic=True)
                    obs, _, end, cut, _ = env.step(a); layer.after_step()
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
    f = 0.35 - d[d.speed_mps > 0.45].nearest_lidar_m
    print(f"{len(d)} takeovers, {len(f)} of them above 0.45 m/s: nearest reading on average {f.mean():.4f} m below 0.35 m, {100 * (f > 0.025).mean():.1f}% more than 0.025 m below")


if __name__ == "__main__":
    main()
