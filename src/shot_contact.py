"""Physical shot placement, contact measurements, and numerical validity checks.

Only initialization may assign the shot pose. During motion the free joint is
integrated by MuJoCo; there is no attachment, position projection, or launch kick.
"""

import mujoco
import numpy as np


SHOT_MASS_KG = 7.26
SHOT_RADIUS_M = 0.055
MAX_TIMESTEP_S = 0.0005
MAX_PENETRATION_M = 0.001
INITIAL_CLEARANCE_M = 0.0005
SEPARATION_M = 0.001


class ContactPhysicsError(RuntimeError):
    """The attempted step cannot be accepted as a valid contact simulation."""


class ShotPlacementError(ValueError):
    """The configured hand pose has no nearby collision-free shot placement."""


class ShotContact:
    def __init__(self, model, data, kinematics):
        self.model = model
        self.data = data
        self.kin = kinematics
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
            ancestor = body
            while ancestor and ancestor != kinematics.right_wrist_body_id:
                ancestor = int(model.body_parentid[ancestor])
            if ancestor:
                self.hand_geoms.append(g)
        self.robot_geom_set = set(self.robot_geoms)
        self.hand_geom_set = set(self.hand_geoms)
        self._force = np.zeros(6)
        self.validate_model()

    def validate_model(self):
        m, shot = self.model, self.geom_id
        if not np.isclose(self.mass_kg, SHOT_MASS_KG):
            raise ValueError("The shot must have mass 7.26 kg")
        if not 0.055 - 1e-9 <= self.radius_m <= 0.065 + 1e-9:
            raise ValueError("The 7.26 kg outdoor shot must have diameter 110–130 mm")
        if m.opt.timestep > MAX_TIMESTEP_S + 1e-12:
            raise ValueError("Shot contact requires a physics timestep of at most 0.0005 s")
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
            return np.array([mujoco.mj_geomDistance(m, d, self.geom_id, g, 0.2, None)
                             for g in geoms])

        def feasible(local):
            gaps = distances(local)
            hand_gap = min(gaps[geoms.index(g)] for g in self.hand_geoms)
            return (gaps.min() >= INITIAL_CLEARANCE_M - 1e-7
                    and hand_gap <= float(m.geom_margin[self.geom_id]) + 1e-7
                    and np.linalg.norm(local - target) <= 0.06)

        best = target if feasible(target) else None
        if best is None:
            for offset in ([0, 0, 0], [0.02, 0.02, 0], [-0.02, 0.02, -0.02]):
                result = minimize(
                    lambda x: float(np.sum((x - target) ** 2)), target + offset,
                    method="SLSQP", bounds=[(0.10, 0.25), (0.035, 0.14), (-0.065, 0.055)],
                    constraints=[{"type": "ineq", "fun": lambda x: distances(x) - INITIAL_CLEARANCE_M}],
                    options={"ftol": 1e-12, "maxiter": 100},
                )
                if result.success and feasible(result.x):
                    best = result.x
                    break
        if best is None:
            d.qpos[:] = original_qpos
            mujoco.mj_forward(m, d)
            raise ShotPlacementError(
                "No collision-free 110 mm shot placement within 60 mm of right_hand_site. "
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
        hand_distance = min(mujoco.mj_geomDistance(
            self.model, self.data, self.geom_id, g, 0.2, None) for g in self.hand_geoms)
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
        if summary["max_penetration_m"] > MAX_PENETRATION_M:
            geom = summary["worst_geom"]
            body = self.model.body(int(self.model.geom_bodyid[geom])).name
            raise ContactPhysicsError(
                f"Shot penetration {summary['max_penetration_m'] * 1000:.3f} mm against "
                f"{body or 'world'} at t={self.data.time:.6f} s exceeds the 1 mm limit. "
                "Step rejected; reduce motion speed or revise the grasp/posture."
            )
