"""Render the simulated rover and its environments with MuJoCo's own renderer (off screen, EGL).
Geometry, sizes and colours are the simulation model's; only lights, background and image size are added."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
from navsim import make_layout, to_xml, RoverEnv

VIS = '''<visual><global offwidth="{w}" offheight="{h}" fovy="38"/><quality shadowsize="8192" offsamples="8"/>
<headlight ambient=".42 .42 .42" diffuse=".28 .28 .28" specular="0 0 0"/><map znear="0.01" zfar="60" shadowclip="{sc}"/></visual>
<asset><texture name="sky" type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="1 1 1" width="64" height="384"/></asset>'''
LIGHT = '<light directional="true" castshadow="true" pos="-2 -3 7" dir=".35 .45 -1" diffuse=".55 .55 .55" specular=".1 .1 .1"/>'


def add_visuals(x, w, h, sc=1.0):
    return x.replace("<worldbody>", VIS.format(w=w, h=h, sc=sc) + "<worldbody>" + LIGHT, 1)


def visual_xml(layout, w, h, sc=1.0):
    # overlapping obstacles of equal height flicker when drawn; each gets a height offset of at most 3 mm in the picture only
    layout = dict(layout, obstacles=[dict(o, h=o["h"] + 1e-4 * (i + 1)) for i, o in enumerate(layout["obstacles"])])
    return add_visuals(to_xml(layout), w, h, sc)


class Shot:
    """Renderer for one layout; env (optional) supplies the state."""

    def __init__(self, layout, w=1600, h=1000, sc=1.0):
        self.m = mujoco.MjModel.from_xml_string(visual_xml(layout, w, h, sc))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.r = mujoco.Renderer(self.m, h, w)
        self.w, self.h = w, h
        self.opt = mujoco.MjvOption()
        self.beams = []
        self.shadows = True

    def tile_floor(self, hx=.42, hy=.32):
        """Show the floor as a small tile under the robot (picture only)."""
        g = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        g = g if g >= 0 else int(np.flatnonzero(self.m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)[0])
        self.m.geom_size[g][:2] = hx, hy
        self.r.close(); self.r = mujoco.Renderer(self.m, self.h, self.w)

    def copy_state(self, env):
        self.d.qpos[:] = env.d.qpos
        self.d.mocap_pos[:] = env.d.mocap_pos
        self.d.mocap_quat[:] = env.d.mocap_quat
        mujoco.mj_forward(self.m, self.d)

    def camera(self, lookat, distance, azimuth, elevation):
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = lookat
        c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
        return c

    def render(self, cam):
        self.r.update_scene(self.d, cam, self.opt)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(self.shadows)
        for a, b, rgba, width in self.beams:
            s = self.r.scene
            if s.ngeom >= s.maxgeom:
                break
            g = s.geoms[s.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
            s.ngeom += 1
        return self.r.render().copy()

    def close(self):
        self.r.close()


def robot_only_layout():
    return {"family": "robot", "start": (0.0, 0.0, 0.0), "goal": (9.0, 9.0), "walls": [], "obstacles": [],
            "wheel_friction": 1.0, "motor_gains": (1.0, 1.0), "layout_seed": 0}
