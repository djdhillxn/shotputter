"""
ShotPutter Package
------------------
Modular whole-body simulation, 51-DOF dexterous hand kinematic/dynamic analysis,
ballistic planning, a glide-inspired control baseline, parameter search, and whole-body
trajectory optimization (traj_opt) for the Unitree H1-2 humanoid performing the 7.26 kg
shot put in MuJoCo.
"""

from .shot import BallisticPlanner, LandingPrediction, ReleaseState
from .controller import (
    RolloutTelemetry,
    ThrowTrajectoryParams,
    WholeBodyShotPutController,
)
from .kinematics import H1Kinematics, VelocityDecomposition, solve_planar_leg_ik
from .dynamics import H1Dynamics, FootContactSummary
from .trajectory_optimizer import (
    OptimizationIterationRecord,
    OptimizationSummary,
    ShotPutTrajectoryOptimizer,
)

__all__ = [
    "BallisticPlanner",
    "ReleaseState",
    "LandingPrediction",
    "WholeBodyShotPutController",
    "ThrowTrajectoryParams",
    "RolloutTelemetry",
    "H1Kinematics",
    "H1Dynamics",
    "VelocityDecomposition",
    "FootContactSummary",
    "solve_planar_leg_ik",
    "ShotPutTrajectoryOptimizer",
    "OptimizationSummary",
    "OptimizationIterationRecord",
]
