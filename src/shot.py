"""
shot.py
-------
The shot: the competition rules it must meet, its contacts with the robot in the physics, and
its flight after release.

ShotContact places the free shot in the hand at reset, measures its contacts and rejects a
physics step it cannot accept. Only initialization may set the shot's pose; during motion MuJoCo
integrates its free joint, with no attachment, position projection or launch kick. Its tolerances
are the controller config's "shot_contact" section (configs/controller/default.json).

BallisticPlanner predicts the flight from the release state, with release height h0 > r_shot:
  x(t) = x0 + vx * t
  y(t) = y0 + vy * t
  z(t) = z0 + vz * t - 0.5 * g * t^2
The shot lands when its bottom touches the floor, z(t_flight) = r_shot:
  t_flight = (vz + sqrt(vz^2 + 2 * g * (z0 - r_shot))) / g

The shot's mass and radius, and gravity, come from the scene (assets/h1_2_shotput_scene.xml); the
rules below only check them.
"""

import math

import mujoco
import numpy as np

from .utils import azimuth_deg, descends

# World Athletics rules for the men's shot put
SHOT_MASS_KG = 7.26                  # the shot's mass
SHOT_DIAMETER_M = (0.110, 0.130)     # allowed diameter of the 7.26 kg shot
SECTOR_ANGLE_DEG = 34.92             # opening angle of the landing sector


# ---------------------------------------------------------------------------- contact
class ContactPhysicsError(RuntimeError):
    """The attempted step cannot be accepted as a valid contact simulation."""


class ShotPlacementError(ValueError):
    """The configured hand pose has no nearby collision-free shot placement."""


class ShotContact:
    """The free shot against the robot and the floor. settings: the controller config's
    "shot_contact" section."""

    def __init__(self, model, data, kinematics, settings):
        self.model = model
        self.data = data
        self.kin = kinematics
        self.settings = settings
        self.geom_id = model.geom("shot_geom").id
        self.body_id = kinematics.shot_body_id
        self.radius_m = float(model.geom_size[self.geom_id, 0])
        self.mass_kg = float(model.body_mass[self.body_id])
        self.robot_geoms = []
        self.hand_geoms = []
        for g in range(model.ngeom):
            body = int(model.geom_bodyid[g])
            if model.body_rootid[body] != kinematics.pelvis_id:
                continue
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            self.robot_geoms.append(g)
            if descends(model, body, kinematics.right_wrist_body_id):
                self.hand_geoms.append(g)
        self.robot_geom_set = set(self.robot_geoms)
        self.hand_geom_set = set(self.hand_geoms)
        self._force = np.zeros(6)
        self.validate_model()

    def validate_model(self):
        m, shot = self.model, self.geom_id
        max_step = self.settings["max_physics_timestep_s"]
        if not np.isclose(self.mass_kg, SHOT_MASS_KG):
            raise ValueError(f"The shot must have mass {SHOT_MASS_KG} kg")
        low, high = SHOT_DIAMETER_M
        if not 0.5 * low - 1e-9 <= self.radius_m <= 0.5 * high + 1e-9:
            raise ValueError(f"The {SHOT_MASS_KG} kg outdoor shot must have diameter "
                             f"{1000 * low:.0f}–{1000 * high:.0f} mm")
        if m.opt.timestep > max_step + 1e-12:
            raise ValueError(f"Shot contact requires a physics timestep of at most {max_step} s")
        disabled = int(m.opt.disableflags)
        required = (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        if disabled & int(required):
            raise ValueError("Shot contact/constraint solving must remain enabled")
        for eq in range(m.neq):
            if (m.eq_type[eq] in (mujoco.mjtEq.mjEQ_WELD, mujoco.mjtEq.mjEQ_CONNECT)
                    and self.body_id in (m.eq_obj1id[eq], m.eq_obj2id[eq])):
                raise ValueError("Remove shot attachment constraints; the shot must be a free contact body")
        if not self.hand_geoms:
            raise ValueError("The throwing hand needs collision geometry")
        for g in [*self.robot_geoms, self.kin.floor_geom_id]:
            if not ((m.geom_contype[shot] & m.geom_conaffinity[g])
                    or (m.geom_contype[g] & m.geom_conaffinity[shot])):
                raise ValueError(f"Shot collision disabled for geom {g}")

    def place_at_reset(self):
        """Fit the center near the hand site, respecting *all* robot surfaces.

        This is geometric initialization, not a guarantee of force closure. An
        unsupported grasp must subsequently slip under physics. Infeasible poses
        are rejected instead of spawning the ball through the hand or torso.
        """
        from scipy.optimize import minimize

        m, d, kin = self.model, self.data, self.kin
        clearance, horizon = self.settings["initial_clearance_m"], self.settings["distance_horizon_m"]
        place = self.settings["placement"]
        qadr = kin.shot_qpos_adr
        wrist = kin.right_wrist_body_id
        rotation = d.xmat[wrist].reshape(3, 3).copy()
        origin = d.xpos[wrist].copy()
        target = m.site_pos[kin.right_hand_site_id].copy()
        original_qpos = d.qpos.copy()
        d.qpos[qadr + 3:qadr + 7] = d.xquat[wrist]
        geoms = [*self.robot_geoms, kin.floor_geom_id]

        def distances(local):
            d.qpos[qadr:qadr + 3] = origin + rotation @ local
            mujoco.mj_kinematics(m, d)
            return np.array([mujoco.mj_geomDistance(m, d, self.geom_id, g, horizon, None)
                             for g in geoms])

        def feasible(local):
            gaps = distances(local)
            hand_gap = min(gaps[geoms.index(g)] for g in self.hand_geoms)
            return (gaps.min() >= clearance - 1e-7
                    and hand_gap <= float(m.geom_margin[self.geom_id]) + 1e-7
                    and np.linalg.norm(local - target) <= place["max_offset_m"])

        best = target if feasible(target) else None
        if best is None:
            box = place["search_box_m"]
            for offset in place["start_offsets_m"]:
                result = minimize(
                    lambda x: float(np.sum((x - target) ** 2)), target + offset,
                    method="SLSQP", bounds=[tuple(box["x"]), tuple(box["y"]), tuple(box["z"])],
                    constraints=[{"type": "ineq", "fun": lambda x: distances(x) - clearance}],
                    options={"ftol": 1e-12, "maxiter": 100},
                )
                if result.success and feasible(result.x):
                    best = result.x
                    break
        if best is None:
            d.qpos[:] = original_qpos
            mujoco.mj_forward(m, d)
            raise ShotPlacementError(
                f"No collision-free {2000 * self.radius_m:.0f} mm shot placement within "
                f"{1000 * place['max_offset_m']:.0f} mm of right_hand_site. "
                "Move the initial throwing arm away from the torso or open the fingers; "
                "the requested posture cannot be initialized with a shot in the hand."
            )
        distances(best)
        mujoco.mj_forward(m, d)
        self.initial_local_center_m = np.array(best).copy()
        return self.summary()

    def park(self, xy):
        """Leave the shot at rest on the floor at xy (a pose with no shot in the hand, e.g. after
        the throw), far from the robot; returns summary()."""
        m, d, kin = self.model, self.data, self.kin
        a = kin.shot_qpos_adr
        d.qpos[a:a + 3] = [xy[0], xy[1], self.radius_m]
        d.qpos[a + 3:a + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(m, d)
        return self.summary()

    def summary(self):
        """Measure contacts at the current, already-forwarded physics state."""
        hand_contacts = robot_contacts = 0
        hand_force = penetration = robot_penetration = 0.0
        floor_contact = False
        worst_geom = None
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if self.geom_id not in (g1, g2):
                continue
            other = g2 if g1 == self.geom_id else g1
            depth = max(0.0, -float(con.dist))
            if depth > penetration:
                penetration, worst_geom = depth, other
            if other in self.robot_geom_set:
                robot_penetration = max(robot_penetration, depth)
            if con.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, self._force)
            normal_force = max(0.0, float(self._force[0]))
            if other in self.hand_geom_set:
                hand_contacts += 1
                hand_force += normal_force
            if other in self.robot_geom_set:
                robot_contacts += 1
            if other == self.kin.floor_geom_id:
                floor_contact = True
        horizon = self.settings["distance_horizon_m"]
        hand_distance = min(mujoco.mj_geomDistance(
            self.model, self.data, self.geom_id, g, horizon, None) for g in self.hand_geoms)
        return {
            "hand_contact_count": hand_contacts,
            "robot_contact_count": robot_contacts,
            "hand_normal_force_n": hand_force,
            "hand_distance_m": float(hand_distance),
            "max_penetration_m": penetration,
            "robot_penetration_m": robot_penetration,
            "floor_contact": floor_contact,
            "worst_geom": worst_geom,
        }

    def check(self, summary):
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            raise ContactPhysicsError("Non-finite physics state")
        limit = self.settings["max_penetration_m"]
        if summary["max_penetration_m"] > limit:
            geom = summary["worst_geom"]
            body = self.model.body(int(self.model.geom_bodyid[geom])).name
            raise ContactPhysicsError(
                f"Shot penetration {summary['max_penetration_m'] * 1000:.3f} mm against "
                f"{body or 'world'} at t={self.data.time:.6f} s exceeds the {1000 * limit:g} mm limit. "
                "Step rejected; reduce motion speed or revise the grasp/posture."
            )


# ----------------------------------------------------------------------------- flight
class ReleaseState:
    """State of the 7.26 kg shot at the first measured separation from the hand."""

    def __init__(self, time_s, pos_m, vel_m_s, hand_jac_vel_m_s, spurious_impulse_m_s,):
        self.time_s = time_s
        self.pos_m = pos_m  # [x0, y0, z0] in world frame (m)
        self.vel_m_s = vel_m_s  # [vx, vy, vz] in world frame (m/s)
        self.hand_jac_vel_m_s = hand_jac_vel_m_s  # J_site(q) * qdot before detachment (m/s)
        self.spurious_impulse_m_s = spurious_impulse_m_s  # ||v_post - v_pre|| assigned at release (always zero; no velocity assignment)

    @property
    def speed_m_s(self):
        return float(np.linalg.norm(self.vel_m_s))

    @property
    def horizontal_speed_m_s(self):
        return float(math.hypot(self.vel_m_s[0], self.vel_m_s[1]))

    @property
    def release_angle_deg(self):
        vh = self.horizontal_speed_m_s
        return float(math.degrees(math.atan2(self.vel_m_s[2], vh)))

    @property
    def azimuth_deg(self):
        return float(azimuth_deg(self.vel_m_s))


class LandingPrediction:
    """Analytical ballistic prediction and comparison with simulated impact."""

    def __init__(
        self,
        flight_time_s,
        apex_height_m,
        predicted_landing_xy_m,
        predicted_flight_distance_m,
        predicted_origin_distance_m,
        optimal_release_angle_deg,
        theoretical_max_distance_m,
    ):
        self.flight_time_s = flight_time_s
        self.apex_height_m = apex_height_m
        self.predicted_landing_xy_m = predicted_landing_xy_m
        self.predicted_flight_distance_m = predicted_flight_distance_m
        self.predicted_origin_distance_m = predicted_origin_distance_m
        self.optimal_release_angle_deg = optimal_release_angle_deg
        self.theoretical_max_distance_m = theoretical_max_distance_m


class BallisticPlanner:
    """Ballistic release planner and analyzer for the shot (gravity g, shot radius r_shot)."""

    def __init__(self, gravity, shot_radius):
        self.g = gravity
        self.r_shot = shot_radius

    @classmethod
    def for_model(cls, model):
        """The scene's own gravity and shot radius."""
        return cls(-float(model.opt.gravity[2]), float(model.geom_size[model.geom("shot_geom").id, 0]))

    def predict_landing(self, pos_m, vel_m_s):
        """
        Compute exact analytical flight time, apex height, and landing coordinates
        when the shot center reaches z = r_shot.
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
        self, release_speed_m_s, release_height_above_ground_m
    ):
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

    def is_in_legal_sector(self, landing_xy_m):
        """
        Check if landing point (x, y) is inside the official 34.92-degree sector
        centered along the +x throwing axis.
        """
        x, y = float(landing_xy_m[0]), float(landing_xy_m[1])
        if x <= 0.0:
            return False
        return abs(azimuth_deg((x, y))) <= 0.5 * SECTOR_ANGLE_DEG
