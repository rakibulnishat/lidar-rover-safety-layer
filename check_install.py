"""Drive a few of the logged runs again and compare them with the stored results (about 1 minute on one processor core).
    python check_install.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import pandas as pd
import torch
from stable_baselines3 import PPO
import step3_online as S3, step5 as S5, step6 as S6, step8 as S8
from navsim import TEST_FAMILIES


def compare(new, ref, layouts, label):
    ref = ref.set_index("layout_seed").loc[list(layouts)]
    ok = (new.outcome.values == ref.outcome.values) & (new.steps.values == ref.steps.values)
    print(f"  {label:44s}" + ", ".join(new.outcome) + ("" if ok.all() else "   <- differs from the stored run"), flush=True)
    return int(ok.sum()), len(ok)


def main():
    torch.set_num_threads(1); res = []
    model = PPO.load(S3.pretrained(0), device="cpu")
    print("Frozen policy, six environments, with and without the safety layer (Section 4.7 of the paper)")
    old = pd.read_csv("step6/frozen_episodes.csv"); L = range(8500, 8503)
    for f in TEST_FAMILIES:
        for layer, arm, name in ((None, "nominal_none", "policy alone"), ("planner", "nominal_planner", "with safety layer")):
            res.append(compare(S6.drive(model, f, L, layer), old[(old.arm == arm) & (old.family == f) & (old.seed == 0)], L, f"{f}, {name}"))
    print("Drifting position estimate, 10% of the distance driven (Section 4.11)")
    L = range(10000, 10002)
    for f in TEST_FAMILIES:
        for arm, name in (("none", "policy alone"), ("planner", "with safety layer")):
            res.append(compare(S8.drive(model, f, L, .10, arm), pd.read_csv(f"step8/runs/p10_{arm}_{f}_s0.csv"), L, f"{f}, {name}"))
    learned = [(f, k, p) for f in ("corridor", "deadend") for k, p in (("online", f"step4/models/long_{f}_online_s0.zip"), ("online_v2", f"step5/models/{f}_online_v2_s0.zip")) if os.path.exists(p)]
    if learned:
        print("Policies after learning, tested with the safety layer (Section 4.5)"); L = range(7000, 7003)
        for f, k, p in learned:
            res.append(compare(S5.drive(PPO.load(p, device="cpu"), f, L, "v2"), pd.read_csv(f"step5/retest/{f}_{k}_s0.csv"), L, f"{f}, learned {'with' if k == 'online_v2' else 'without'} the layer"))
    else:
        print("Policies after learning: skipped, their files are on the release page (see README.md)")
    same, n = (sum(r[i] for r in res) for i in (0, 1))
    print(f"{same} of {n} runs match the stored results exactly.")
    if same < n:
        print("Small differences can come from another processor or another library version. The study used the versions in requirements.txt.")
    return same == n


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
