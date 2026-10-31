"""
ballistics.py
-------------
Projectile flight physics, optimal release angle calculation, and landing
sector impact prediction for the 7.26 kg shot put.

Standard Projectile Equations (with release height h0 > r_shot):
  x(t) = x0 + vx * t
  y(t) = y0 + vy * t
  z(t) = z0 + vz * t - 0.5 * g * t^2

Impact occurs when the bottom of the shot touches the floor:
  z(t_flight) = r_shot  (0.06 m)
  => t_flight = (vz + sqrt(vz^2 + 2 * g * (z0 - r_shot))) / g
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class ReleaseState:
    """State of the 7.26 kg shot at the instant of weld detachment."""
    time_s: float
    pos_m: np.ndarray          # [x0, y0, z0] in world frame (m)
    vel_m_s: np.ndarray        # [vx, vy, vz] in world frame (m/s)
    hand_jac_vel_m_s: np.ndarray  # J_site(q) * qdot before detachment (m/s)
    spurious_impulse_m_s: float   # ||v_post - v_pre|| across weld deactivation

    @property
    def speed_m_s(self) -> float:
        return float(np.linalg.norm(self.vel_m_s))

    @property
    def horizontal_speed_m_s(self) -> float:
        return float(math.hypot(self.vel_m_s[0], self.vel_m_s[1]))

    @property
    def release_angle_deg(self) -> float:
        vh = self.horizontal_speed_m_s
        return float(math.degrees(math.atan2(self.vel_m_s[2], vh)))

    @property
    def azimuth_deg(self) -> float:
        return float(math.degrees(math.atan2(self.vel_m_s[1], self.vel_m_s[0])))


@dataclass
class LandingPrediction:
    """Analytical ballistic prediction and comparison with simulated impact."""
    flight_time_s: float
    apex_height_m: float
    predicted_landing_xy_m: np.ndarray
    predicted_flight_distance_m: float
    predicted_origin_distance_m: float
    optimal_release_angle_deg: float
    theoretical_max_distance_m: float


class BallisticPlanner:
    """
    Ballistic release planner and analyzer for the 7.26 kg shot put.
    """

    SHOT_MASS_KG: float = 7.26
    SHOT_RADIUS_M: float = 0.06
    GRAVITY_M_S2: float = 9.81
    IAAF_CIRCLE_RADIUS_M: float = 1.0675
    IAAF_SECTOR_ANGLE_DEG: float = 34.92

    def __init__(self, gravity: float = 9.81, shot_radius: float = 0.06) -> None:
        self.g = gravity
        self.r_shot = shot_radius

    def predict_landing(self, pos_m: np.ndarray, vel_m_s: np.ndarray) -> LandingPrediction:
        """
        Compute exact analytical flight time, apex height, and landing coordinates
        when the shot center reaches z = r_shot (0.06 m).
        """
        x0, y0, z0 = float(pos_m[0]), float(pos_m[1]), float(pos_m[2])
        vx, vy, vz = float(vel_m_s[0]), float(vel_m_s[1]), float(vel_m_s[2])
        vh = math.hypot(vx, vy)
        v_tot = math.sqrt(vh * vh + vz * vz)

        h_eff = max(0.0, z0 - self.r_shot)
        disc = vz * vz + 2.0 * self.g * h_eff
        t_flight = (vz + math.sqrt(disc)) / self.g if disc >= 0.0 else 0.0

        x_land = x0 + vx * t_flight
        y_land = y0 + vy * t_flight
        flight_dist = math.hypot(x_land - x0, y_land - y0)
        origin_dist = math.hypot(x_land, y_land)

        if vz > 0.0:
            apex_z = z0 + (vz * vz) / (2.0 * self.g)
        else:
            apex_z = z0

        opt_angle_deg, max_flight_dist = self.optimal_release_angle(v_tot, h_eff)

        return LandingPrediction(
            flight_time_s=t_flight,
            apex_height_m=apex_z,
            predicted_landing_xy_m=np.array([x_land, y_land], dtype=float),
            predicted_flight_distance_m=flight_dist,
            predicted_origin_distance_m=origin_dist,
            optimal_release_angle_deg=opt_angle_deg,
            theoretical_max_distance_m=max_flight_dist,
        )

    def optimal_release_angle(
        self, release_speed_m_s: float, release_height_above_ground_m: float
    ) -> tuple[float, float]:
        """
        For a given release speed v0 and effective release height h = z0 - r_shot,
        the range R(theta) = (v0 * cos(theta) / g) * (v0 * sin(theta) + sqrt(v0^2 sin^2(theta) + 2 g h))
        is maximized at:
          sin(theta*) = 1 / sqrt(2 + 2 * g * h / v0^2)
        Note: Because h > 0 (~1.5 m), the optimal shot put release angle is strictly < 45 deg
        (typically 30-42 deg depending on release speed v0)!
        """
        v0 = max(1e-6, float(release_speed_m_s))
        h = max(0.0, float(release_height_above_ground_m))
        sin_theta_opt = 1.0 / math.sqrt(2.0 + (2.0 * self.g * h) / (v0 * v0))
        theta_opt_rad = math.asin(min(1.0, sin_theta_opt))
        max_range = (v0 * v0 / self.g) * math.sqrt(1.0 + (2.0 * self.g * h) / (v0 * v0))
        return math.degrees(theta_opt_rad), max_range

    def is_in_legal_sector(self, landing_xy_m: np.ndarray) -> bool:
        """
        Check if landing point (x, y) is inside the official 34.92-degree sector
        centered along the +x throwing axis.
        """
        x, y = float(landing_xy_m[0]), float(landing_xy_m[1])
        if x <= 0.0:
            return False
        angle_deg = abs(math.degrees(math.atan2(y, x)))
        return angle_deg <= 0.5 * self.IAAF_SECTOR_ANGLE_DEG
