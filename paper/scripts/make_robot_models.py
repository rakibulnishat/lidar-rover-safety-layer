"""Write the robot and one scene per environment as MuJoCo model files (paper/robot_model/). Open them with: python -m mujoco.viewer
Run from the top folder: python paper/scripts/make_robot_models.py"""
import json, os, sys
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import sim_render as SR
from navsim import make_layout, to_xml
M = "paper/robot_model"
FAMS = ["clutter", "corridor", "deadend", "moving", "slip", "low"]
os.makedirs(M, exist_ok=True)


def make_models():
    xml = lambda L: SR.add_visuals(to_xml(L), 1280, 960)      # exact physics model plus lights and a white background
    open(f"{M}/rover.xml", "w").write(xml(SR.robot_only_layout()))
    for f in ("sparse", "dense", *FAMS):
        L = make_layout(f, 6000); open(f"{M}/scene_{f}.xml", "w").write(xml(L))
        json.dump(L, open(f"{M}/layout_{f}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    make_models(); print(sorted(os.listdir(M)))
