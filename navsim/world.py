"""navsim - environment families: layout generation, solvability check, MuJoCo XML.

A layout is a plain dict, fully determined by (family, layout_seed).
Families
  training : sparse, dense
  unseen   : clutter, corridor, deadend, moving, slip, low
"""
import numpy as np
from .config import RobotCfg, SimCfg

TRAIN_FAMILIES = ("sparse", "dense")
TEST_FAMILIES = ("clutter", "corridor", "deadend", "moving", "slip", "low")
ALL_FAMILIES = TRAIN_FAMILIES + TEST_FAMILIES


# ---------------------------------------------------------------- primitives
def _box(x, y, hx, hy, h, yaw=0.0, low=False):
    return {"type": "box", "x": float(x), "y": float(y), "hx": float(hx), "hy": float(hy),
            "h": float(h), "yaw": float(yaw), "low": bool(low), "move": None}


def _cyl(x, y, r, h, low=False):
    return {"type": "cyl", "x": float(x), "y": float(y), "r": float(r), "h": float(h),
            "yaw": 0.0, "low": bool(low), "move": None}


def _random_obstacles(rng, n, start, goal, size_lo, size_hi, sim, keep_out=0.7, existing=()):
    half = sim.arena / 2 - 0.3
    obs, tries = [], 0
    while len(obs) < n and tries < 5000:
        tries += 1
        x, y = rng.uniform(-half, half, 2)
        s = rng.uniform(size_lo, size_hi)
        if np.hypot(x - start[0], y - start[1]) < keep_out + s or np.hypot(x - goal[0], y - goal[1]) < keep_out + s:
            continue
        if rng.random() < 0.5:
            o = _cyl(x, y, s, sim.wall_h)
        else:
            o = _box(x, y, s, rng.uniform(size_lo, size_hi), sim.wall_h, yaw=rng.uniform(0, np.pi))
        obs.append(o)
    return obs


# ------------------------------------------------------------ occupancy / BFS
def _occupancy(layout, sim, robot, res=0.05):
    n = int(round(sim.arena / res))
    xs = (np.arange(n) + 0.5) * res - sim.arena / 2
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    occ = np.zeros((n, n), bool)
    infl = robot.radius + 0.05
    for o in layout["obstacles"] + layout["walls"]:
        if o["move"] is not None:
            continue  # moving obstacles are not part of the static solvability test
        dx, dy = X - o["x"], Y - o["y"]
        if o["type"] == "cyl":
            occ |= np.hypot(dx, dy) < o["r"] + infl
        else:
            c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            qx, qy = np.maximum(np.abs(lx) - o["hx"], 0), np.maximum(np.abs(ly) - o["hy"], 0)
            occ |= np.hypot(qx, qy) < infl
    # arena boundary
    edge = int(np.ceil(infl / res))
    occ[:edge, :] = occ[-edge:, :] = occ[:, :edge] = occ[:, -edge:] = True
    return occ, xs


def solvable(layout, sim=SimCfg(), robot=RobotCfg()):
    """Breadth-first search on an inflated occupancy grid: is there a static path start->goal?"""
    occ, xs = _occupancy(layout, sim, robot)
    res = xs[1] - xs[0]
    to_idx = lambda p: tuple(int(np.clip(round((v + sim.arena / 2) / res - 0.5), 0, len(xs) - 1)) for v in p[:2])
    s, g = to_idx(layout["start"]), to_idx(layout["goal"])
    if occ[s] or occ[g]:
        return False
    seen = np.zeros_like(occ)
    seen[s] = True
    frontier = [s]
    while frontier:
        nxt = []
        for i, j in frontier:
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and not occ[a, b] and not seen[a, b]:
                    if (a, b) == g:
                        return True
                    seen[a, b] = True
                    nxt.append((a, b))
        frontier = nxt
    return False


# ------------------------------------------------------------------ families
def _start_goal(rng, sim):
    half = sim.arena / 2
    start = (-half + 0.6, rng.uniform(-half + 0.6, half - 0.6), rng.uniform(-np.pi / 2, np.pi / 2))
    goal = (half - 0.6, rng.uniform(-half + 0.6, half - 0.6))
    return start, goal


def _build(family, rng, sim):
    start, goal = _start_goal(rng, sim)
    walls, obstacles = [], []
    friction, gains = 1.0, (1.0, 1.0)
    if family == "sparse":
        obstacles = _random_obstacles(rng, 8, start, goal, 0.15, 0.35, sim)
    elif family == "dense":
        obstacles = _random_obstacles(rng, 16, start, goal, 0.15, 0.35, sim)
    elif family == "clutter":
        obstacles = _random_obstacles(rng, 30, start, goal, 0.10, 0.22, sim, keep_out=0.6)
    elif family == "corridor":
        # 3 interior walls across the arena, each with one gap, gaps alternate sides -> zig-zag corridor
        half = sim.arena / 2
        for k, x in enumerate((-1.2, 0.0, 1.2)):
            gap_c = rng.uniform(0.6, 1.8) * (1 if k % 2 == 0 else -1)
            gap_w = rng.uniform(0.75, 0.95)
            lo, hi = gap_c - gap_w / 2, gap_c + gap_w / 2
            if lo > -half:
                walls.append(_box(x, (-half + lo) / 2, 0.05, (lo + half) / 2, sim.wall_h))
            if hi < half:
                walls.append(_box(x, (hi + half) / 2, 0.05, (half - hi) / 2, sim.wall_h))
        obstacles = _random_obstacles(rng, 4, start, goal, 0.12, 0.2, sim)
    elif family == "deadend":
        # U-shaped trap opening toward the start, centred on the start-goal line
        mx, my = 0.0, (start[1] + goal[1]) / 2
        depth, width = rng.uniform(1.0, 1.5), rng.uniform(1.2, 1.8)
        back_x = mx + depth / 2
        walls += [_box(back_x, my, 0.05, width / 2, sim.wall_h),
                  _box(mx, my + width / 2, depth / 2, 0.05, sim.wall_h),
                  _box(mx, my - width / 2, depth / 2, 0.05, sim.wall_h)]
        obstacles = _random_obstacles(rng, 6, start, goal, 0.15, 0.3, sim, keep_out=0.7)
        # remove random obstacles that overlap the trap
        obstacles = [o for o in obstacles if not (abs(o["x"] - mx) < depth / 2 + 0.5 and abs(o["y"] - my) < width / 2 + 0.5)]
    elif family == "moving":
        obstacles = _random_obstacles(rng, 8, start, goal, 0.15, 0.3, sim)
        half = sim.arena / 2 - 1.0
        for _ in range(5):
            o = _cyl(rng.uniform(-half, half), rng.uniform(-half, half), rng.uniform(0.15, 0.25), sim.wall_h)
            ang = rng.uniform(0, np.pi)
            amp, period = rng.uniform(0.6, 1.2), rng.uniform(8, 16)   # peak speed = 2*pi*amp/period <= ~0.94 m/s
            o["move"] = {"ax": float(np.cos(ang)), "ay": float(np.sin(ang)), "amp": float(amp),
                         "period": float(period), "phase": float(rng.uniform(0, 2 * np.pi))}
            obstacles.append(o)
    elif family == "slip":
        obstacles = _random_obstacles(rng, 16, start, goal, 0.15, 0.35, sim)
        friction = float(rng.uniform(0.06, 0.12))   # slippery floor: below the ~0.15 grip that a_max needs
        gains = tuple(float(g) for g in rng.uniform(0.7, 1.0, 2))   # unequal motor response -> drift
    elif family == "low":
        obstacles = _random_obstacles(rng, 16, start, goal, 0.15, 0.35, sim)
        for o in obstacles:
            if rng.random() < 0.4:
                o["h"], o["low"] = 0.08, True     # below the LiDAR plane: invisible to the scan, still hits the chassis
    else:
        raise ValueError(f"unknown family {family}")
    return {"family": family, "start": start, "goal": goal, "walls": walls, "obstacles": obstacles,
            "wheel_friction": friction, "motor_gains": gains}


def make_layout(family, layout_seed, sim=SimCfg(), robot=RobotCfg(), max_tries=200):
    """Deterministic, solvable layout for (family, layout_seed)."""
    rng = np.random.default_rng([ALL_FAMILIES.index(family), int(layout_seed)])
    for attempt in range(max_tries):
        lay = _build(family, rng, sim)
        if solvable(lay, sim, robot):
            lay["layout_seed"], lay["attempts"] = int(layout_seed), attempt + 1
            return lay
    raise RuntimeError(f"no solvable layout for {family} seed {layout_seed}")


# ----------------------------------------------------------------------- XML
def to_xml(layout, sim=SimCfg(), robot=RobotCfg()):
    R, S = robot, sim
    half = S.arena / 2
    g = []
    # arena walls (group 1 = things the LiDAR can see and the robot can hit)
    for (x, y, hx, hy) in ((half + 0.05, 0, 0.05, half + 0.1), (-half - 0.05, 0, 0.05, half + 0.1),
                           (0, half + 0.05, half + 0.1, 0.05), (0, -half - 0.05, half + 0.1, 0.05)):
        g.append(f'<geom name="arena_{len(g)}" type="box" group="1" size="{hx} {hy} {S.wall_h/2}" '
                 f'pos="{x} {y} {S.wall_h/2}" rgba=".6 .6 .65 1"/>')
    for i, o in enumerate(layout["walls"]):
        g.append(f'<geom name="wall_{i}" type="box" group="1" size="{o["hx"]} {o["hy"]} {o["h"]/2}" '
                 f'pos="{o["x"]} {o["y"]} {o["h"]/2}" euler="0 0 {np.degrees(o["yaw"])}" rgba=".55 .55 .6 1"/>')
    mocap = []
    for i, o in enumerate(layout["obstacles"]):
        rgba = ".9 .75 .2 1" if o["low"] else ".8 .45 .3 1"
        if o["type"] == "cyl":
            geom = f'type="cylinder" size="{o["r"]} {o["h"]/2}"'
        else:
            geom = f'type="box" size="{o["hx"]} {o["hy"]} {o["h"]/2}" euler="0 0 {np.degrees(o["yaw"])}"'
        if o["move"] is None:
            g.append(f'<geom name="obs_{i}" group="1" {geom} pos="{o["x"]} {o["y"]} {o["h"]/2}" rgba="{rgba}"/>')
        else:
            mocap.append(f'<body name="mov_{i}" mocap="true" pos="{o["x"]} {o["y"]} {o["h"]/2}">'
                         f'<geom name="obs_{i}" group="1" {geom} rgba=".3 .5 .85 1"/></body>')
    wz = R.wheel_radius - R.chassis_z           # wheel centre relative to chassis centre
    caster_r = 0.02
    cz = caster_r - R.chassis_z
    lz = R.lidar_height - R.chassis_z
    fr = layout["wheel_friction"]
    sx, sy, syaw = layout["start"]
    rover = f'''
    <body name="rover" pos="{sx} {sy} {R.chassis_z}" euler="0 0 {np.degrees(syaw)}">
      <freejoint name="root"/>
      <geom name="chassis" type="box" group="2" size="{R.chassis_hx} {R.chassis_hy} {R.chassis_hz}" mass="{R.chassis_mass}" rgba=".2 .6 .3 1"/>
      <geom name="caster" type="sphere" group="2" size="{caster_r}" pos="{R.chassis_hx - 0.03} 0 {cz}" friction="0 0 0" priority="1" condim="1" mass="0.05"/>
      <geom name="lidar" type="cylinder" group="2" size="0.035 0.02" pos="0 0 {lz - 0.02}" mass="0.15" rgba=".1 .1 .1 1"/>
      <site name="lidar_site" pos="0 0 {lz}"/>
      <body name="wheel_l" pos="{R.wheel_x} {R.wheel_track/2} {wz}">
        <joint name="wl" type="hinge" axis="0 1 0" armature="0.01" damping="0.01"/>
        <geom name="wheel_l" type="cylinder" group="2" size="{R.wheel_radius} {R.wheel_halfwidth}" euler="90 0 0" mass="{R.wheel_mass}" friction="{fr} 0.005 0.0001" priority="1" rgba=".1 .1 .1 1"/>
      </body>
      <body name="wheel_r" pos="{R.wheel_x} {-R.wheel_track/2} {wz}">
        <joint name="wr" type="hinge" axis="0 1 0" armature="0.01" damping="0.01"/>
        <geom name="wheel_r" type="cylinder" group="2" size="{R.wheel_radius} {R.wheel_halfwidth}" euler="90 0 0" mass="{R.wheel_mass}" friction="{fr} 0.005 0.0001" priority="1" rgba=".1 .1 .1 1"/>
      </body>
    </body>'''
    gx, gy = layout["goal"]
    return f'''<mujoco model="navsim_{layout["family"]}_{layout.get("layout_seed", 0)}">
  <option timestep="{S.timestep}" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" group="0" size="{half + 1} {half + 1} 0.1" friction="1 0.005 0.0001" rgba=".85 .85 .8 1"/>
    <site name="goal" type="cylinder" size="{S.goal_tol} 0.002" pos="{gx} {gy} 0.002" rgba=".2 .8 .2 .4"/>
    {"".join(g)}
    {"".join(mocap)}
    {rover}
  </worldbody>
  <actuator>
    <velocity name="ml" joint="wl" kv="{R.motor_kv}"/>
    <velocity name="mr" joint="wr" kv="{R.motor_kv}"/>
  </actuator>
</mujoco>'''
