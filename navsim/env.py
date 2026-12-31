"""navsim - 3D MuJoCo LiDAR rover environment (Gymnasium API).

Action  a in [-1, 1]^2 : v = (a0 + 1)/2 * v_max  (forward only),  w = a1 * w_max
          The environment rate-limits (v, w) to the robot's acceleration limits, so every controller
          (DWA or RL) faces the same dynamics.
Obs     [scan / range_max (n_beams), goal_dist / arena, cos(bearing), sin(bearing), v / v_max, w / w_max]
Episode ends on collision (any contact between a robot geom and a wall or obstacle), on reaching
the goal (within goal_tol), or after max_steps control steps (truncation).
"""
import numpy as np
import mujoco
import gymnasium as gym
from .config import RobotCfg, SimCfg
from .world import make_layout, to_xml, ALL_FAMILIES


class RoverEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, families=("sparse", "dense"), robot=RobotCfg(), sim=SimCfg(), seed=0, noise=True):
        self.R, self.S = robot, sim
        self.families = tuple(families)
        for f in self.families:
            assert f in ALL_FAMILIES, f
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        n = robot.n_beams
        self.angles = np.arange(n) * 2 * np.pi / n               # beam angles in the robot frame (0 = forward)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (n + 5,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.m = self.d = None

    # ------------------------------------------------------------ model setup
    def _load(self, layout):
        self.layout = layout
        self.m = mujoco.MjModel.from_xml_string(to_xml(layout, self.S, self.R))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.rover_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rover")
        rover_bodies = {self.rover_id,
                        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wheel_l"),
                        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wheel_r")}
        self.robot_geoms = np.array([m.geom_bodyid[i] in rover_bodies for i in range(m.ngeom)])
        self.hazard_geoms = (m.geom_group == 1)              # walls + obstacles (static and moving)
        self.lidar_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "lidar_site")
        self.ray_group = np.array([0, 1, 0, 0, 0, 0], np.uint8)  # rays see group 1 only
        self.ray_geomid = np.zeros(self.R.n_beams, np.int32)
        self.ray_dist = np.zeros(self.R.n_beams, np.float64)
        self.movers = []
        for i, o in enumerate(layout["obstacles"]):
            if o["move"] is not None:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"mov_{i}")
                self.movers.append((m.body_mocapid[bid], o))
        self.gains = np.array(layout["motor_gains"])

    # ------------------------------------------------------------------ state
    def pose(self):
        q = self.d.qpos
        w, x, y, z = q[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return float(q[0]), float(q[1]), float(yaw)

    def scan(self):
        """2D LiDAR scan in the robot frame, horizontal plane at lidar_height. Returns ranges (n_beams,)."""
        x, y, yaw = self.pose()
        pnt = self.d.site_xpos[self.lidar_site].copy()
        ang = yaw + self.angles
        vec = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], 1).ravel()
        mujoco.mj_multiRay(self.m, self.d, pnt, vec, self.ray_group, 1, self.rover_id,
                           self.ray_geomid, self.ray_dist, None, self.R.n_beams, self.R.range_max)
        r = np.where(self.ray_dist < 0, self.R.range_max, np.minimum(self.ray_dist, self.R.range_max))
        if self.noise:
            r = r + self.rng.normal(0, self.R.noise_std, r.shape)
            r = np.where(self.rng.random(r.shape) < self.R.dropout, self.R.range_max, r)
            r = np.clip(r, 0.0, self.R.range_max)
        return r

    def goal_vector(self):
        x, y, yaw = self.pose()
        gx, gy = self.layout["goal"]
        dist = float(np.hypot(gx - x, gy - y))
        bearing = float(np.arctan2(gy - y, gx - x) - yaw)
        return dist, (bearing + np.pi) % (2 * np.pi) - np.pi

    def _obs(self, scan):
        dist, b = self.goal_vector()
        return np.concatenate([scan / self.R.range_max,
                               [min(dist / self.S.arena, 1.0), np.cos(b), np.sin(b),
                                self.v / self.R.v_max, self.w / self.R.w_max]]).astype(np.float32)

    def _collided(self):
        d = self.d
        for k in range(d.ncon):
            g1, g2 = d.contact[k].geom1, d.contact[k].geom2
            if (self.robot_geoms[g1] and self.hazard_geoms[g2]) or (self.robot_geoms[g2] and self.hazard_geoms[g1]):
                return True
        return False

    def _move_obstacles(self):
        t = self.d.time
        for mid, o in self.movers:
            mv = o["move"]
            s = mv["amp"] * np.sin(2 * np.pi * t / mv["period"] + mv["phase"])
            self.d.mocap_pos[mid, 0] = o["x"] + s * mv["ax"]
            self.d.mocap_pos[mid, 1] = o["y"] + s * mv["ay"]

    # ------------------------------------------------------------------- API
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        family = options.get("family") or self.families[self.rng.integers(len(self.families))]
        lseed = options.get("layout_seed")
        if lseed is None:
            lseed = int(self.rng.integers(10**6, 10**9))   # training layouts drawn far from the fixed test seeds
        self._load(make_layout(family, lseed, self.S, self.R))
        self.v = self.w = 0.0
        self.t = 0
        mujoco.mj_forward(self.m, self.d)
        self.prev_dist = self.goal_vector()[0]
        scan = self.scan()
        return self._obs(scan), {"family": family, "layout_seed": int(lseed)}

    def command_from_action(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        return (a[0] + 1) / 2 * self.R.v_max, a[1] * self.R.w_max

    def action_from_command(self, v, w):
        return np.array([2 * v / self.R.v_max - 1, w / self.R.w_max], np.float32)

    def step(self, action):
        R, S = self.R, self.S
        v_cmd, w_cmd = self.command_from_action(action)
        dt = S.timestep * S.substeps
        self.v = float(np.clip(v_cmd, self.v - R.a_max * dt, self.v + R.a_max * dt))
        self.w = float(np.clip(w_cmd, self.w - R.alpha_max * dt, self.w + R.alpha_max * dt))
        # differential-drive inverse kinematics -> wheel angular speed targets
        vl = (self.v - self.w * R.wheel_track / 2) / R.wheel_radius
        vr = (self.v + self.w * R.wheel_track / 2) / R.wheel_radius
        self.d.ctrl[:] = np.array([vl, vr]) * self.gains
        collision = False
        for _ in range(S.substeps):
            self._move_obstacles()
            mujoco.mj_step(self.m, self.d)
            if self._collided():
                collision = True
                break
        self.t += 1
        dist, _ = self.goal_vector()
        success = (not collision) and dist < S.goal_tol
        reward = S.r_progress * (self.prev_dist - dist) + S.r_time
        if collision:
            reward += S.r_collision
        if success:
            reward += S.r_goal
        self.prev_dist = dist
        terminated = collision or success
        truncated = (not terminated) and self.t >= S.max_steps
        scan = self.scan()
        info = {"collision": collision, "success": success, "dist": dist, "t": self.t}
        return self._obs(scan), float(reward), terminated, truncated, info
