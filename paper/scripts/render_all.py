"""Render the rover (4 views) and the sensing picture. Run from the folder that holds navsim/ and step4.py."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, mujoco
from PIL import Image
import sim_render as SR, step4 as S4
from navsim import make_layout, RoverEnv, TEST_FAMILIES
from navsim.world import _box
W, H = 1800, 1200
OUT = "paper/renders"
os.makedirs(OUT, exist_ok=True)
s = SR.Shot(SR.robot_only_layout(), W, H, sc=0.4); s.opt.geomgroup[1] = 0; s.tile_floor()
VIEWS = {"robot_perspective": ([0, 0, .06], .70, 215, -26), "robot_side": ([0, 0, .07], .62, 90, -2),
         "robot_top": ([0, 0, .05], .62, 90, -89.9), "robot_front": ([0, 0, .07], .62, 180, -3)}
for n, (la, dist, az, el) in VIEWS.items():
    Image.fromarray(s.render(s.camera(la, dist, az, el))).save(f"{OUT}/{n}.png")
s.close()
for f in ("sparse", "dense", *TEST_FAMILIES):
    s = SR.Shot(make_layout(f, 6000), W, H)
    Image.fromarray(s.render(s.camera([-.15, .1, -.2], 12.6, 118, -48))).save(f"{OUT}/env_{f}.png"); s.close()
# what each sensor sees: a low (0.08 m) and a tall obstacle; rays are the simulator's own readings with noise off
lay = SR.robot_only_layout()
lay["obstacles"] = [_box(.62, .20, .11, .11, .08, low=True), _box(.80, -.30, .12, .12, .4)]
env = RoverEnv(families=("sparse",), seed=0); env._load(lay); env.v = env.w = 0.; env.noise = False
mujoco.mj_forward(env.m, env.d)
li, lo = env.scan(), S4.SafetySense(env, 0).low_ring()
s = SR.Shot(lay, W, H, sc=0.4); s.copy_state(env); s.shadows = False
for vals, n, z, cap, rgba, rad in ((li, 72, .15, 1.5, (0, .45, .70, .85), .0024), (lo, 36, .05, 1.5, (.84, .37, 0, 1), .0032)):
    for k, r in enumerate(vals):
        a = 2 * np.pi * k / n
        if np.cos(a) > .6:
            s.beams.append(([0, 0, z], [min(r, cap) * np.cos(a), min(r, cap) * np.sin(a), z], rgba, rad))
Image.fromarray(s.render(s.camera([.45, 0, .06], 1.55, 62, -27))).save(f"{OUT}/sensors.png"); s.close()
k = round(np.degrees(np.arctan2(.20, .62)) / 10)
print("toward the low obstacle: LiDAR", li[2 * k].round(2), "m, ring", lo[k].round(2), "m")
