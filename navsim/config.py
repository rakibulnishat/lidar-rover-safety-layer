"""navsim - configuration.

All robot numbers here are PLACEHOLDERS until the real test robot is designed.
When the robot exists, replace them with measured values and re-run every stage.
"""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class RobotCfg:
    # chassis (box, half sizes in m)
    chassis_hx: float = 0.15
    chassis_hy: float = 0.10
    chassis_hz: float = 0.04
    chassis_z: float = 0.06          # chassis centre height above ground
    chassis_mass: float = 2.0
    # wheels (differential drive)
    wheel_radius: float = 0.04
    wheel_halfwidth: float = 0.01
    wheel_track: float = 0.24        # distance between wheel centres
    wheel_x: float = -0.05           # wheel axle position along chassis
    wheel_mass: float = 0.2
    wheel_friction: float = 1.0
    motor_kv: float = 5.0            # velocity-servo gain of each wheel motor
    # command limits (applied by the environment to every controller alike)
    v_max: float = 0.5               # m/s, forward only
    w_max: float = 1.5               # rad/s
    a_max: float = 1.0               # m/s^2 linear acceleration limit
    alpha_max: float = 3.0           # rad/s^2 angular acceleration limit
    radius: float = 0.20             # circumscribed radius used by planners
    # 2D LiDAR (one horizontal plane)
    lidar_height: float = 0.15       # scan plane above ground
    n_beams: int = 72                # 5 degree resolution
    range_max: float = 3.5           # m, readings capped here
    noise_std: float = 0.01          # m, Gaussian range noise
    dropout: float = 0.01            # probability a beam returns range_max


@dataclass(frozen=True)
class SimCfg:
    timestep: float = 0.005          # physics step, s
    substeps: int = 20               # physics steps per control step -> 10 Hz control
    max_steps: int = 600             # 60 s episode limit
    goal_tol: float = 0.30           # m, success radius
    arena: float = 6.0               # square arena side, m
    wall_h: float = 0.40             # wall / standard obstacle height, m
    # reward (used by RL arms; DWA ignores it)
    r_progress: float = 5.0
    r_goal: float = 10.0
    r_collision: float = -10.0
    r_time: float = -0.01


def as_dict():
    return {"robot": asdict(RobotCfg()), "sim": asdict(SimCfg())}
