"""
ShotPutter Package
------------------
Modular whole-body simulation, kinematic/dynamic analysis, ballistic planning,
and trajectory optimization for the Unitree H1-2 humanoid performing the 7.26 kg
shot put in MuJoCo.
"""

from .ballistics import BallisticPlanner, ReleaseState, LandingPrediction
from .controller import WholeBodyShotPutController, ThrowTrajectoryParams
from .kinematics_dynamics import H1KinematicsDynamics

__all__ = [
    "BallisticPlanner",
    "ReleaseState",
    "LandingPrediction",
    "WholeBodyShotPutController",
    "ThrowTrajectoryParams",
    "H1KinematicsDynamics",
]
