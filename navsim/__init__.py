"""navsim - 3D MuJoCo LiDAR rover simulator for the learning-on-the-job navigation study."""
from .config import RobotCfg, SimCfg, as_dict
from .world import make_layout, solvable, to_xml, TRAIN_FAMILIES, TEST_FAMILIES, ALL_FAMILIES
from .env import RoverEnv
from .dwa import DWA

__version__ = "0.1.0"
