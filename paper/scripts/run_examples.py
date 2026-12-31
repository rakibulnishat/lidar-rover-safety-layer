"""Re-drive logged example layouts and keep the full path. Example rule, fixed in code: policy seed 0, frozen; for each family the
first long-stream layout that the policy alone crashed in and the policy with safety layer v2 solved. Outcomes must equal the logs."""
import json, os, sys
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, pandas as pd, torch
from stable_baselines3 import PPO
import step5 as S5, step3_online as S3
from navsim import RoverEnv, TEST_FAMILIES
torch.set_num_threads(1)


def pick(family, seed=0):
    a = pd.read_csv("step4/runs/long_%s_frozen_s%d.csv" % (family, seed)).set_index("layout_seed").outcome
    b = pd.read_csv("step5/runs/%s_frozen_v2_s%d.csv" % (family, seed)).set_index("layout_seed").outcome
    ok = [s for s in b.index if a[s] == "collision" and b[s] == "success"]
    return ok[0]


def drive(model, family, s, layer_kind, on_step=None):
    env = RoverEnv(families=(family,), seed=s)
    obs, _ = env.reset(seed=s, options={"family": family, "layout_seed": s})
    layer = S5.Layer(env, s, layer_kind) if layer_kind else None
    rows, term, trunc = [], False, False
    x, y, th = env.pose(); rows.append((0, x, y, th, 0, 0))
    if on_step: on_step(env, False)
    while not (term or trunc):
        near = False
        if layer:
            near, a, _ = layer.command(obs)
        if not near:
            a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        if layer: layer.after_step()
        x, y, th = env.pose(); rows.append((env.t, x, y, th, int(near), int(layer.cautious) if layer else 0))
        if on_step: on_step(env, near)
    return env, pd.DataFrame(rows, columns=["step", "x", "y", "yaw", "dwa_drives", "slip_mode"]), S3.outcome_of(info)


if __name__ == "__main__":
    model = PPO.load(S3.pretrained(0), device="cpu"); out = []; sel = {}
    for f in TEST_FAMILIES:
        s = pick(f); sel[f] = s
        for arm, kind, want in (("frozen", None, "collision"), ("frozen_v2", "v2", "success")):
            _, df, o = drive(model, f, s, kind)
            assert o == want, (f, s, arm, o)
            df.insert(0, "arm", arm); df.insert(0, "layout_seed", s); df.insert(0, "family", f); out.append(df)
            print(f, s, arm, o, len(df) - 1, "steps; DWA share", round(df.dwa_drives.mean(), 2))
    pd.concat(out).to_csv("paper/example_paths.csv", index=False)
    json.dump(sel, open("paper/example_layouts.json", "w"), indent=1)
