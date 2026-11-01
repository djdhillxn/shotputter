"""
ShotPutter Package
------------------
Modular whole-body simulation, 51-DOF dexterous hand kinematic/dynamic analysis,
ballistic planning, a glide-inspired control baseline, and parameter search for the
Unitree H1-2 humanoid performing the 7.26 kg shot put in MuJoCo.
"""

from .ballistics import BallisticPlanner, LandingPrediction, ReleaseState
from .controller import (
    RolloutTelemetry,
    ThrowTrajectoryParams,
    WholeBodyShotPutController,
)
from .kinematics_dynamics import H1KinematicsDynamics, VelocityDecomposition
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
    "H1KinematicsDynamics",
    "VelocityDecomposition",
    "ShotPutTrajectoryOptimizer",
    "OptimizationSummary",
    "OptimizationIterationRecord",
]
