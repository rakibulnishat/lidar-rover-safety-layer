"""navsim - Dynamic Window Approach (Fox, Burgard & Thrun, 1997), mapless local version.

Uses exactly the information the RL policy gets: the current LiDAR scan, the goal distance and
bearing, and the current (v, w). No map and no global planner.

Scoring of each reachable (v, w) arc over `horizon` seconds:
  progress  - reduction of the goal distance at the arc end, normalised by v_max * horizon
  heading   - alignment of the end-of-arc heading with the goal direction
  clearance - smallest obstacle clearance along the arc, saturating at clear_cap
  velocity  - v / v_max
Admissible arcs: the robot can brake to a stop before any obstacle on the arc; when it is already
inside the safety radius (robot radius + safety_margin), arcs that move it away (clearance not decreasing) are also allowed.
Recovery (standard in practical DWA): if no arc is admissible, rotate in place toward the more open
side and keep that direction until an arc becomes admissible; if the goal distance has not improved
by stuck_eps in stuck_steps steps, spend escape_steps steps preferring open space over the goal.
Create a new DWA object per episode (it keeps a short history).
"""
import numpy as np


class DWA:
    def __init__(self, robot, dt_ctrl=0.1, horizon=2.0, sim_dt=0.1, nv=9, nw=21,
                 w_goal=1.0, w_heading=0.3, w_clear=0.3, w_vel=0.2, clear_cap=0.5, safety_margin=0.10,
                 stuck_steps=50, stuck_eps=0.10, escape_steps=30):
        self.R = robot
        self.dt_ctrl, self.horizon, self.sim_dt = dt_ctrl, horizon, sim_dt
        self.nv, self.nw = nv, nw
        self.wg, self.wh, self.wc, self.wv, self.cap = w_goal, w_heading, w_clear, w_vel, clear_cap
        self.margin = safety_margin
        self.stuck_steps, self.stuck_eps, self.escape_steps = stuck_steps, stuck_eps, escape_steps
        n = robot.n_beams
        self.angles = np.arange(n) * 2 * np.pi / n
        self.steps = int(round(horizon / sim_dt))
        self.best_dist, self.since_best, self.escape_left = np.inf, 0, 0
        self.n_escapes, self.n_rotate_recoveries, self.rot_dir = 0, 0, 0.0

    def params(self):
        return {"horizon": self.horizon, "nv": self.nv, "nw": self.nw, "w_goal": self.wg, "w_heading": self.wh,
                "w_clear": self.wc, "w_vel": self.wv, "clear_cap": self.cap, "safety_margin": self.margin, "stuck_steps": self.stuck_steps,
                "stuck_eps": self.stuck_eps, "escape_steps": self.escape_steps}

    def _arcs(self, v, w):
        R = self.R
        vs = np.linspace(max(0.0, v - R.a_max * self.dt_ctrl), min(R.v_max, v + R.a_max * self.dt_ctrl), self.nv)
        ws = np.linspace(max(-R.w_max, w - R.alpha_max * self.dt_ctrl), min(R.w_max, w + R.alpha_max * self.dt_ctrl), self.nw)
        V, W = np.meshgrid(vs, ws, indexing="ij")
        V, W = V.ravel(), W.ravel()
        t = np.arange(0, self.steps + 1) * self.sim_dt          # include t = 0 (current pose)
        th = W[:, None] * t[None, :]
        straight = np.abs(W)[:, None] < 1e-6
        safe_w = np.where(straight, 1.0, W[:, None])
        X = np.where(straight, V[:, None] * t, V[:, None] / safe_w * np.sin(th))
        Y = np.where(straight, 0.0, V[:, None] / safe_w * (1 - np.cos(th)))
        return V, W, X, Y, th

    def act(self, scan, goal_dist, goal_bearing, v, w):
        R = self.R
        if goal_dist < self.best_dist - self.stuck_eps:
            self.best_dist, self.since_best = goal_dist, 0
        else:
            self.since_best += 1
        if self.escape_left == 0 and self.since_best >= self.stuck_steps:
            self.escape_left, self.since_best = self.escape_steps, 0
            self.best_dist, self.n_escapes = goal_dist, self.n_escapes + 1
        escaping = self.escape_left > 0
        if escaping:
            self.escape_left -= 1

        V, W, X, Y, th = self._arcs(v, w)
        hit = scan < R.range_max - 1e-3
        px, py = scan[hit] * np.cos(self.angles[hit]), scan[hit] * np.sin(self.angles[hit])
        if px.size:
            dd = np.hypot(X[:, :, None] - px[None, None, :], Y[:, :, None] - py[None, None, :])
            clear_t = dd.min(axis=2) - (R.radius + self.margin)  # (arcs, time) clearance along each arc
        else:
            clear_t = np.full(X.shape, R.range_max)
        now = clear_t[:, 0]
        blocked = clear_t[:, 1:] <= 0
        any_block = blocked.any(1)
        first = np.where(any_block, (np.argmax(blocked, axis=1) + 1) * self.sim_dt, np.inf)
        with np.errstate(invalid="ignore"):
            dist_before = np.where(any_block, V * first, np.inf)
        can_stop = V ** 2 / (2 * R.a_max) < dist_before - 0.02
        moving_away = (now <= 0) & (np.diff(clear_t, axis=1).min(1) >= -1e-3) & (clear_t[:, -1] > now + 1e-3)
        admissible = ((now > 0) & can_stop) | moving_away
        if not admissible.any():
            # rotate in place toward the more open side and stay with that choice
            if self.rot_dir == 0.0:
                left = scan[(self.angles > 0) & (self.angles < np.pi)].mean()
                right = scan[self.angles > np.pi].mean()
                self.rot_dir = 1.0 if left >= right else -1.0
                self.n_rotate_recoveries += 1
            return 0.0, self.rot_dir * R.w_max
        self.rot_dir = 0.0
        clearance = clear_t.min(1)
        gx, gy = goal_dist * np.cos(goal_bearing), goal_dist * np.sin(goal_bearing)
        d_end = np.hypot(gx - X[:, -1], gy - Y[:, -1])
        progress = (goal_dist - d_end) / (R.v_max * self.horizon)
        err = np.arctan2(gy - Y[:, -1], gx - X[:, -1]) - th[:, -1]
        heading = 1 - np.abs((err + np.pi) % (2 * np.pi) - np.pi) / np.pi
        clear = np.clip(clearance, 0, self.cap) / self.cap
        vel = V / R.v_max
        if escaping:
            open_end = np.clip(clear_t[:, -1], 0, R.range_max) / R.range_max
            score = 1.0 * open_end + 0.5 * clear + 0.3 * vel + 0.1 * heading
        else:
            score = self.wg * progress + self.wh * heading + self.wc * clear + self.wv * vel
        score[~admissible] = -np.inf
        k = int(np.argmax(score))
        return float(V[k]), float(W[k])
