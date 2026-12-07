"""
shot.py
-------
The shot: the competition rules it must meet, its contacts with the robot in the physics, and
its flight after release.

ShotContact places the free shot in the hand at reset, measures its contacts and rejects a
physics step it cannot accept: one that pushes the shot more than max_penetration_m into the robot,
or more than max_floor_penetration_m into the ground (a landing shot sinks a few mm into it). Only
initialization may set the shot's pose; during motion MuJoCo integrates its free joint, with no
attachment, position projection or launch kick. Its tolerances are the controller config's
"shot_contact" section (configs/controller/default.json).

ballistic_flight predicts the free flight from the release state (pos, vel) under gravity g,
landing when the shot's bottom touches the floor, z(t_flight) = r_shot:
  t_flight = (vz + sqrt(vz^2 + 2 * g * (z0 - r_shot))) / g
  land_xy  = [x0 + vx * t_flight, y0 + vy * t_flight]

The shot's mass and radius, and gravity, come from the scene (assets/h1_2_shotput_scene.xml, or as
the trajectory optimization's robot.shot_mass_kg and shot_diameter_m set them); the rules below only
check them.
"""

import math

import mujoco
import numpy as np

from .utils import descends

# New optimizer runs use the common diameter. The contact model also reads saved scenes at the
# competition diameters used by earlier runs.
SHOT_DIAMETER_M = 0.110
# World Athletics rules for the shot put: each implement's mass (kg) and its allowed diameter (m)
SHOT_RULES = {7.26: (0.110, 0.130),      # the men's shot (the scene's: 110 mm)
              4.0: (0.095, 0.110)}       # the women's shot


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
        rule = next((mass for mass in SHOT_RULES if np.isclose(self.mass_kg, mass)), None)
        if rule is None:
            raise ValueError(f"The shot must have one of the competition masses {sorted(SHOT_RULES)} kg, "
                             f"not {self.mass_kg} kg")
        low, high = SHOT_RULES[rule]
        if not 0.5 * low - 1e-9 <= self.radius_m <= 0.5 * high + 1e-9:
            raise ValueError(f"The {rule} kg outdoor shot must have diameter "
                             f"{1000 * low:.0f}–{1000 * high:.0f} mm, not {2000 * self.radius_m:.0f} mm")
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

        def lowered(local):
            """local moved straight at the nearest hand surface until the shot is clearance from it:
            a shot smaller than the one the hand site was made for (110 mm) lies on the palm."""
            fromto = np.zeros(6)
            for _ in range(10):
                d.qpos[qadr:qadr + 3] = origin + rotation @ local
                mujoco.mj_kinematics(m, d)
                gap, g = min((mujoco.mj_geomDistance(m, d, self.geom_id, g, horizon, None), g) for g in self.hand_geoms)
                if abs(gap - clearance) < 1e-9:
                    break
                mujoco.mj_geomDistance(m, d, self.geom_id, g, horizon, fromto)
                toward = rotation.T @ (fromto[3:] - fromto[:3])        # the shot's surface to the hand's, wrist frame
                local = local + (gap - clearance) * toward / np.linalg.norm(toward)
            return local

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
        if best is None and feasible(lowered(target)):  # a smaller shot, clear of the hand at the site
            best = lowered(target)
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
        hand_force = penetration = robot_penetration = floor_penetration = 0.0
        floor_contact = False
        worst_geom = worst_robot_geom = None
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
                if depth > robot_penetration:
                    robot_penetration, worst_robot_geom = depth, other
            elif other == self.kin.floor_geom_id:
                floor_penetration = max(floor_penetration, depth)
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
            "floor_penetration_m": floor_penetration,
            "floor_contact": floor_contact,
            "worst_geom": worst_geom,
            "worst_robot_geom": worst_robot_geom,
        }

    def check(self, summary):
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            raise ContactPhysicsError("Non-finite physics state")
        limit = self.settings["max_penetration_m"]
        if summary["robot_penetration_m"] > limit:
            body = self.model.body(int(self.model.geom_bodyid[summary["worst_robot_geom"]])).name
            raise ContactPhysicsError(
                f"Shot penetration {summary['robot_penetration_m'] * 1000:.3f} mm against "
                f"{body} at t={self.data.time:.6f} s exceeds the {1000 * limit:g} mm limit. "
                "Step rejected; reduce motion speed or revise the grasp/posture."
            )
        limit = self.settings["max_floor_penetration_m"]
        if summary["floor_penetration_m"] > limit:
            raise ContactPhysicsError(
                f"Shot sank {summary['floor_penetration_m'] * 1000:.3f} mm into the floor at t={self.data.time:.6f} s, "
                f"more than the {1000 * limit:g} mm limit. Step rejected."
            )


# ----------------------------------------------------------------------------- flight
class ReleaseState:
    """State of the shot at the first measured separation from the hand."""

    def __init__(self, time_s, pos_m, vel_m_s):
        self.time_s = time_s
        self.pos_m = pos_m  # [x0, y0, z0] in world frame (m)
        self.vel_m_s = vel_m_s  # [vx, vy, vz] in world frame (m/s)


def ballistic_flight(pos, vel, g, radius):
    """(flight_s, land_xy) of a free shot released at pos (3,) with velocity vel (3,) under
    gravity g > 0, landing when its centre reaches height radius (radicand floored at 1e-12)."""
    pos, vel = np.asarray(pos, dtype=float), np.asarray(vel, dtype=float)
    flight = (vel[2] + math.sqrt(max(vel[2] ** 2 + 2.0 * g * (pos[2] - radius), 1e-12))) / g
    return flight, pos[:2] + vel[:2] * flight
