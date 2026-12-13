"""
stance.py
---------
Standing still: the one model of a stance on the floor, used by everything that stands the H1-2
still: a keyframe pose file's balance solve and hold (src/controller.py), the trajectory
optimization's start and end stances and force fits (src/traj_opt.py), and the physics playback's
finish (src/playback.py).

  Soles            the soles' geometry: each sole's outline, centre, toe and named contact points
  StanceModel      the robot with contacts switched off in its equations of motion, so that the
                   floor's and the hand's forces are inputs: pose x <-> qpos, kinematics with exact
                   Jacobians, inverse dynamics with those forces, collision clearances, and the rows
                   of a stance held still (static_rows): the equations of motion at rest, each sole
                   point's force within friction, each foot's centre of pressure inside its sole
  static_forces    the floor's forces and the motors' torques that hold a given pose, each foot
                   pushing as nearly as it can straight down through the middle of its sole (no
                   point pulls); hold_torques: the same for a state of the full physics model
  solve_stance     the stance nearest a human prior that holds still in that model: both soles flat
                   on the floor, a given share of the weight on the left foot, every motor within a
                   share of its torque limit, the pose file's foot spots, pelvis heading and upright
                   trunk, and the throwing hand palm-up under the shot, clear of the body
  ankle_feedback   centre-of-mass feedback through the ankles, which holds a stance

The controller runs solve_stance from reset() when the pose file's "balance_solve" section is on
(configs/README.md). Run this file for a report of a pose file's solve, or to store its "solved"
entries:

    python -m src.stance configs/waypoints/the_pilot.json
    python -m src.stance configs/waypoints/the_pilot.json --write-solved
"""

import copy
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection

from .kinematics import H1Kinematics
from .utils import descends, euler_to_quat, heading, mesh_vertices, quat_to_euler, skew, world_vertices

FOOT_ORIGIN_HEIGHT_M = 0.045   # the ankle-roll body origin above the flat sole (both feet; the mesh: 44.9999998 mm)
SOLE_POINTS = ("tip+y", "tip-y", "toe+y", "toe-y", "heel+y", "heel-y", "tip")   # a foot's contact points (Soles)
LEG_INDICES = np.arange(12)    # actuator order: left leg 0..5, right leg 6..11
# Cradle tilt: world 'up' in the wrist-yaw link frame. A perfectly level palm lets the
# free 7.26 kg ball roll at 2-3 deg of wobble (the 1 Nm fingers cannot grip it), so
# the palm is tipped ~11 deg toward the finger wall (-x) and ~11 deg toward the side
# wall (-z): gravity keeps the ball pressed into that corner of the cupped hand.
# Tilts from 5 to 14 deg all kept the ball through a slow 20 s whole-body turn; past
# ~17 deg the arm is over-constrained.
PALM_UP_WRIST = (-0.2, 1.0, -0.2)
SIDES = ("left", "right")


class Soles:
    """The soles of the two feet, the one floor-contact geometry of the project, in each foot's body
    frame (the ankle-roll links). A sole is one rigid plate (H1-2 has no toe joint), flat
    FOOT_ORIGIN_HEIGHT_M below the ankle origin. Its outline is the convex hull of the foot mesh's
    lowest vertices: 81 mm wide, tapering over its front 38 mm to a 44 mm straight front edge. On it:
        center           the mean of the outline's vertices: where a foot standing still pushes
        toe              the middle of the front edge: where a foot on its toes pivots, and where a
                         pose file's foot spot is held
        named points     SOLE_POINTS, the contact points of the stance and the trajectory optimization:
            tip+y, tip-y     the ends of the front edge
            tip              its middle (the toe)
            toe+y, toe-y     the front ends of the full width, where the taper starts
            heel+y, heel-y   the back ends of the full width
    points: the named points that are contact points, per foot; point_body and point_local list them,
    the left foot's first."""

    def __init__(self, model, kin, points=SOLE_POINTS):
        self.body = {"left": kin.left_foot_body_id, "right": kin.right_foot_body_id}
        self.geom = {"left": kin.left_foot_geom_id, "right": kin.right_foot_geom_id}
        self.outline, self.center, self.toe = {}, {}, {}
        named = {}
        for side in SIDES:
            poly, z = self._outline(model, self.geom[side])
            if abs(z + FOOT_ORIGIN_HEIGHT_M) > 1e-6:
                raise ValueError(f"the {side} sole is {-z:.6f} m below its ankle, not FOOT_ORIGIN_HEIGHT_M")
            self.outline[side] = poly
            self.center[side] = np.array([poly[:, 0].mean(), poly[:, 1].mean(), z])
            front = poly[poly[:, 0] > poly[:, 0].max() - 0.01]
            self.toe[side] = np.array([poly[:, 0].max(), front[:, 1].mean(), self.center[side][2]])
            named[side] = self._named(poly, self.center[side][2], self.toe[side])
        self.points = tuple(points)
        if not set(self.points) <= set(SOLE_POINTS):     # e.g. 'ball', which runs solved before 2026-11-27 list
            raise ValueError(f"sole points {sorted(set(self.points) - set(SOLE_POINTS))}: not among {list(SOLE_POINTS)}")
        self.per_foot = len(self.points)
        self.nc = 2 * self.per_foot
        self.point_body = [self.body[side] for side in SIDES for _ in self.points]
        self.point_local = np.array([named[side][name] for side in SIDES for name in self.points])

    @staticmethod
    def _outline(model, geom_id, thickness_m=0.002):
        """The sole's outline (the convex hull of the lowest mesh vertices) in the foot body frame, and
        the height of the sole plane."""
        verts = mesh_vertices(model, geom_id)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[geom_id])
        verts_body = verts @ rot.reshape(3, 3).T + model.geom_pos[geom_id]
        z_sole = float(verts_body[:, 2].min())
        sole = verts_body[verts_body[:, 2] < z_sole + thickness_m]
        hull = ConvexHull(sole[:, :2])
        return sole[hull.vertices], z_sole

    @staticmethod
    def _named(poly, z, toe):
        """Every point of SOLE_POINTS on the outline poly, at the sole plane z."""
        lo, hi = poly[:, :2].min(axis=0), poly[:, :2].max(axis=0)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        named = {}
        for sx, edge in ((1.0, "toe"), (-1.0, "heel")):
            for sy, sign in ((1.0, "+y"), (-1.0, "-y")):
                i = int(np.argmax(sx * (poly[:, 0] - mid[0]) / half[0] + sy * (poly[:, 1] - mid[1]) / half[1]))
                named[edge + sign] = [poly[i, 0], poly[i, 1], z]
        front = poly[poly[:, 0] > hi[0] - 0.001]     # the straight front edge (its ends round off within 1 mm)
        named["tip+y"], named["tip-y"] = [hi[0], front[:, 1].max(), z], [hi[0], front[:, 1].min(), z]
        named["tip"] = [toe[0], toe[1], z]
        return named

    def world(self, d, side, local):
        """A point given in a foot's frame, in the world, at the kinematics in d."""
        body = self.body[side]
        return d.xpos[body] + d.xmat[body].reshape(3, 3) @ local

    def center_world(self, d, side):
        return self.world(d, side, self.center[side])

    def toe_world(self, d, side):
        return self.world(d, side, self.toe[side])

    def points_world(self, d):
        """World positions of the contact points (the left foot's, then the right foot's)."""
        lf, rf, pf = self.point_body[0], self.point_body[self.per_foot], self.per_foot
        return np.vstack([d.xpos[lf] + self.point_local[:pf] @ d.xmat[lf].reshape(3, 3).T,
                          d.xpos[rf] + self.point_local[pf:] @ d.xmat[rf].reshape(3, 3).T])

    def lowest(self, model, d):
        """Lowest world z of the two foot meshes."""
        return min(float(world_vertices(model, d, self.geom[side])[:, 2].min()) for side in SIDES)

    def feet(self):
        """Each foot's contact points: (range of left-foot indices, range of right-foot indices)."""
        return range(0, self.per_foot), range(self.per_foot, self.nc)

    def margin_rows(self, delta, toe=False):
        """Rows of 'centre of pressure inside the sole by delta', as coefficients on the contact points'
        vertical forces (zero for an unloaded foot): per foot, one row per edge of the outline its
        points span (their convex hull in the foot frame: the sides, the taper to the tip, the heel),
        the centre of pressure at least delta inside it. The front edge only with toe: a moving foot
        may stand on its tip edge, a foot with toe cannot finish on it."""
        rows = []
        for feet in self.feet():
            loc = self.point_local[list(feet), :2]
            edges = ConvexHull(loc).equations          # n . p + c <= 0 inside, n the outward unit normal
            edges = edges[np.argsort(np.arctan2(edges[:, 1], edges[:, 0]))]
            front = edges[:, 0] > 0.9                  # the edge that faces forward
            for n0, n1, c in np.vstack([edges[~front]] + ([edges[front]] if toe else [])):
                row = np.zeros(self.nc)
                row[list(feet)] = -(loc @ np.array([n0, n1]) + c) - delta
                rows.append(row)
        return np.array(rows)                      # (rows, number of contact points)

    def support(self, delta):
        """The vertices of each foot's outline of contact points shrunk by delta on every side, in the
        foot frame on the sole's plane: (their bodies, their local positions). The trajectory
        optimization's capture point stays inside the ones on the floor."""
        bodies, local = [], []
        for feet in self.feet():
            loc = self.point_local[list(feet), :2]
            edges = ConvexHull(loc).equations.copy()   # n . p + c <= 0 inside
            edges[:, 2] += delta
            inner = loc.mean(axis=0)
            if (edges[:, :2] @ inner + edges[:, 2]).max() >= 0.0:
                raise ValueError(f"a margin of {delta} m leaves nothing of the sole inside its outline")
            corners = HalfspaceIntersection(edges, inner).intersections
            corners = np.unique(np.round(corners, 9), axis=0)
            corners = corners[np.argsort(np.arctan2(*(corners - inner).T[::-1]))]
            bodies += [self.point_body[feet[0]]] * len(corners)
            local += [[x, y, self.point_local[feet[0], 2]] for x, y in corners]
        return bodies, np.array(local)


STILL_FRICTION = 0.3        # mu_s of a still stance (MuJoCo's soft friction gives sideways force only by creeping)
STILL_MARGIN_M = 0.015      # a still foot's centre of pressure this far inside its outline (every edge but the front)
FD_STEP = 1e-6              # StanceModel.pose_columns' step in solve_stance
FLAT_POINTS = ("heel+y", "heel-y", "tip+y")   # three points that set a sole's plane: on the floor, the sole is flat
GRIP_UP = np.array(PALM_UP_WRIST, dtype=float) / np.linalg.norm(PALM_UP_WRIST)
ARM = ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint")
WRIST = ("right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")
ARM_MARGIN_RAD = 0.03       # the throwing arm's joints stay this far inside their range
GRIP_CLEARANCE_M = 0.015    # the shot and the throwing hand clear the rest of the body by this much
STANCE_WEIGHTS = {"prior": 0.5, "arm_prior": 0.5, "wrist_prior": 0.05, "upper_prior": 1.0,
                  "level": 0.5, "palm": 10.0, "placement": 5.0, "yaw": 3.0,
                  "centre": 50.0, "share": 1.0, "spread": 0.03}   # solve_stance's residuals
BIG = 1e19                  # IPOPT's infinity

BODY = 27                 # actuators 0..26: legs, torso, arms. The fingers keep the grip they settle into.
NX = 6 + BODY             # pose coordinates: pelvis x, y, z, yaw, pitch, roll and the 27 joints
CLEARANCE = {"min_distance_m": 0.005, "horizon_m": 0.05}   # StanceModel's default clearances


def self_collision_pairs(m, root):
    """The pairs of the robot's geoms (the body tree from root) that MuJoCo's physics collides, filtered
    as mj_collision does (contype and conaffinity; not one welded body, nor a welded body and its
    parent unless that filter is off; not excluded), less the pairs inside one hand (bodies below the
    same wrist yaw link): those are the grip's own. (n, 2), each pair (a, b) with a < b."""
    weld, parent = m.body_weldid, m.body_parentid
    palms = [m.body(f"{side}_wrist_yaw_link").id for side in SIDES]
    hand = [next((p for p in palms if descends(m, b, p)), -1) for b in range(m.nbody)]
    excluded = set(m.exclude_signature.tolist())
    filter_parent = not m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
    geoms = [g for g in range(m.ngeom)
             if m.body_rootid[m.geom_bodyid[g]] == root and (m.geom_contype[g] or m.geom_conaffinity[g])]
    out = []
    for i, a in enumerate(geoms):
        for b in geoms[i + 1:]:
            ba, bb = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
            wa, wb = int(weld[ba]), int(weld[bb])
            if (wa == wb or filter_parent and wa and wb and (wa == weld[parent[wb]] or wb == weld[parent[wa]])
                    or not (m.geom_contype[a] & m.geom_conaffinity[b] or m.geom_contype[b] & m.geom_conaffinity[a])
                    or {(ba << 16) + bb, (bb << 16) + ba} & excluded or hand[ba] >= 0 and hand[ba] == hand[bb]):
                continue
            out.append((a, b))
    return np.array(out, dtype=int).reshape(-1, 2)


class StanceModel:
    """The robot as the stance and the trajectory optimization model it: MuJoCo's own model with
    contacts, joint limits and equality constraints switched off in the equations of motion, so
    that the floor's and the hand's forces are inputs. A pose is x = [pelvis x, y, z, yaw, pitch,
    roll, the 27 body joints] (the fingers and the shot stay as in template); kinematics with exact
    Jacobians, the sole contact points (Soles), collision clearances, inverse dynamics with the
    floor and hand forces, and the rows of a stance held still (static_rows).
    model: the scene (copied); points: the sole contact points (Soles); template: the qpos the pose
    fills in (default qpos0); center: where the shot sits in the right wrist-yaw link's frame (default
    the right hand site); clearance: {min_distance_m, horizon_m} (CLEARANCE)."""

    def __init__(self, model, points=SOLE_POINTS, template=None, center=None, clearance=None):
        clearance = clearance or CLEARANCE
        m = copy.deepcopy(model)                   # equations of motion only
        m.opt.disableflags |= (int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
                               | int(mujoco.mjtDisableBit.mjDSBL_EQUALITY))
        self.m = m
        self.d = mujoco.MjData(m)        # the pose being evaluated
        self.aux = mujoco.MjData(m)      # other poses' kinematics
        kin = H1Kinematics(m, self.d)
        self.kin = kin
        self.names = [m.joint(int(j)).name for j in kin.act_joint_ids[:BODY]]
        self.qadr = kin.act_qpos_adr[:BODY].copy()
        self.dofs = np.r_[np.arange(6), kin.act_dof_adr[:BODY]]
        self.tau_max = m.actuator_ctrlrange[:BODY, 1].copy()
        ids = kin.act_joint_ids[:BODY]
        self.q_lo, self.q_hi = m.jnt_range[ids, 0].copy(), m.jnt_range[ids, 1].copy()
        self.gravity = m.opt.gravity.copy()
        self.g = abs(float(self.gravity[2]))
        self.wrist = kin.right_wrist_body_id
        self.pelvis = kin.pelvis_id
        self.shot_mass = float(m.body_mass[kin.shot_body_id])
        self.shot_geom = m.geom("shot_geom").id
        self.shot_radius = float(m.geom_size[self.shot_geom, 0])
        self.robot_mass = float(m.body_subtreemass[kin.pelvis_id])
        self.weight = (self.robot_mass + self.shot_mass) * self.g
        self.shot_weight = self.shot_mass * self.g
        site = m.site("right_hand_site").id
        self.center = np.array(m.site_pos[site] if center is None else center, dtype=float)
        self.normals = None                        # the cradle walls (the trajectory optimization's)
        self.template = np.array(m.qpos0 if template is None else template, dtype=float)
        self.points = tuple(points)
        self.soles = Soles(m, kin, self.points)
        self.corner_body, self.corner_local = self.soles.point_body, self.soles.point_local   # the left foot's first
        self.nc, self.per_foot = self.soles.nc, self.soles.per_foot
        self.horizon = clearance["horizon_m"]
        self._dependencies()
        self._collision_groups(clearance["min_distance_m"])
        self._diff = np.zeros(m.nv)
        self.torso = m.body("torso_link").id

    def _dependencies(self):
        """Which pose coordinates can change which equation-of-motion row, point, or force term."""
        m = self.m
        x_of_dof = {int(dof): 6 + j for j, dof in enumerate(self.kin.act_dof_adr[:BODY])}
        x_of_dof.update({i: i for i in range(6)})

        def ancestors(dof):
            out = set()
            while dof >= 0:
                out.add(int(dof))
                dof = int(m.dof_parentid[dof])
            return out

        def body_dofs(body):
            out = set()
            while body > 0:
                for j in range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body]):
                    start = m.jnt_dofadr[j]
                    count = 6 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
                    out.update(range(start, start + count))
                body = int(m.body_parentid[body])
            return out

        anc = {int(d): ancestors(d) for d in self.dofs}
        self.row_x = []                  # per equation row: pose coordinates it depends on
        for d in self.dofs:
            linked = anc[int(d)] | {int(e) for e in self.dofs if int(d) in anc[int(e)]}
            self.row_x.append(sorted({x_of_dof[e] for e in linked if e in x_of_dof} | set(range(6))))
        self.chain_x = lambda body: sorted({x_of_dof[e] for e in body_dofs(body) if e in x_of_dof})
        foot_dofs = [body_dofs(b) for b in self.corner_body]
        wrist_dofs = body_dofs(self.wrist)
        self.row_corner = np.array([[int(d) in foot_dofs[c] for c in range(self.nc)] for d in self.dofs])
        self.row_hand = np.array([int(d) in wrist_dofs for d in self.dofs])
        self.hand_x = self.chain_x(self.wrist)
        self.corner_x = [self.chain_x(b) for b in self.corner_body]
        self.feet_x = sorted(set(self.corner_x[0]) | set(self.corner_x[-1]))
        self.moves = [np.isin(np.arange(NX), chain)                      # the pose coordinates that move
                      for chain in (self.corner_x[0], self.corner_x[self.per_foot], self.hand_x)]  # each foot, the hand

    def _collision_groups(self, margin_m):
        m = self.m
        names = [m.body(i).name for i in range(m.nbody)]
        leg = lambda s: {f"{s}_{n}_link" for n in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")}
        arm = lambda s, f: ({f"{s}_shoulder_yaw_link", f"{s}_elbow_link", f"{s}_wrist_roll_link",
                             f"{s}_wrist_pitch_link", f"{s}_wrist_yaw_link"} | {n for n in names if n.startswith(f)})
        trunk = {"pelvis", "torso_link"}
        colliding = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        geoms = lambda bodies: [g for g in colliding if names[m.geom_bodyid[g]] in bodies]
        hand = {names[b] for b in range(m.nbody) if descends(m, b, self.wrist)}
        robot = {names[b] for b in range(1, m.nbody) if m.body_rootid[b] == self.pelvis}
        # the shoulder pitch and roll links, which the arm groups leave out (an arm starts at its yaw link)
        shoulders = {f"{s}_shoulder_{j}_link" for s in ("left", "right") for j in ("pitch", "roll")}
        groups = [
            ("legs", geoms(leg("left")), geoms(leg("right")), margin_m),
            ("right arm-trunk", geoms(arm("right", "R_")), geoms(trunk), margin_m),
            ("left arm-trunk", geoms(arm("left", "L_")), geoms(trunk), margin_m),
            ("arms", geoms(arm("left", "L_")), geoms(arm("right", "R_")), margin_m),
            ("arms-legs", geoms(arm("left", "L_") | arm("right", "R_")), geoms(leg("left") | leg("right")), margin_m),
            ("right hand-shoulders", geoms(hand | {"right_wrist_roll_link", "right_wrist_pitch_link"}),    # forearm and hand
             geoms(shoulders), margin_m),
            ("shoulders-torso", geoms({"left_shoulder_roll_link", "right_shoulder_roll_link"}), geoms({"torso_link"}), margin_m),
            ("shot-body", [self.shot_geom], geoms(robot - hand), margin_m),        # last: grip_groups takes it
        ]
        pairs = lambda name, a, b, margin: (name, *(g.ravel() for g in np.meshgrid(np.array(a), np.array(b), indexing="ij")),
                                             margin)
        self.groups = [pairs(*group) for group in groups]
        self.group_margin = np.array([g[3] for g in self.groups])
        # the grip of a stance (solve_stance): the carried shot clear of the body, the hand clear of the
        # trunk and the left upper arm across the chest (a turning chest could press the fingers into it)
        chest = trunk | {"left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link", "left_elbow_link"}
        self.grip_groups = [self.groups[-1], pairs("hand-chest", geoms(hand), geoms(chest), GRIP_CLEARANCE_M)]

    # ---------------------------------------------------------------------- kinematics
    def qpos(self, x):
        q = self.template.copy()
        q[0:3] = x[0:3]
        q[3:7] = euler_to_quat(x[3], x[4], x[5])
        q[self.qadr] = x[6:]
        return q

    def pose(self, qpos):
        x = np.empty(NX)
        x[0:3] = qpos[0:3]
        x[3:6] = quat_to_euler(qpos[3:7])
        x[6:] = qpos[self.qadr]
        return x

    def fk(self, x, com=False, data=None):
        d = self.aux if data is None else data
        d.qpos[:] = self.qpos(x)
        mujoco.mj_kinematics(self.m, d)
        if com:
            mujoco.mj_comPos(self.m, d)
        return d

    def shot_point(self, d):
        return d.xpos[self.wrist] + d.xmat[self.wrist].reshape(3, 3) @ self.center

    def corners(self, d):
        """World positions of the sole points (the left foot's, then the right foot's)."""
        return self.soles.points_world(d)

    def point_jacobian(self, d, point, body):
        jac = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jac, None, point, body)
        return jac[:, self.dofs]

    def body_jacobians(self, d, body):
        """Translational Jacobian of the body origin and rotational Jacobian (3 x 33 each)."""
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jacp, jacr, d.xpos[body], body)
        return jacp[:, self.dofs], jacr[:, self.dofs]

    def point_jacobians(self, d, body, points):
        """Jacobians (n, 3, 33) of world points fixed to a body: v_p = v_o + w x (p - o)."""
        jp, jr = self.body_jacobians(d, body)
        r = np.asarray(points, dtype=float).reshape(-1, 3) - d.xpos[body]
        return jp[None] + np.cross(jr.T[None], r[:, None, :]).transpose(0, 2, 1)

    def shot_jacobians(self, d):
        """Jacobians (3 x 33 each) of the shot point in the cradle and of the hand's rotation (its
        angular velocity)."""
        jp, jr = self.body_jacobians(d, self.wrist)
        return jp + np.cross(jr.T, self.shot_point(d) - d.xpos[self.wrist]).T, jr

    @staticmethod
    def euler_rates(x):
        """The pelvis's angular velocity in its own frame (MuJoCo's free-joint velocity) per unit rate
        of its yaw, pitch and roll (columns), for R = Rz(yaw) Ry(pitch) Rx(roll)."""
        sp, cp, sr, cr = math.sin(x[4]), math.cos(x[4]), math.sin(x[5]), math.cos(x[5])
        return np.array([[-sp, 0.0, 1.0], [sr * cp, cr, 0.0], [cr * cp, -sr, 0.0]])

    @staticmethod
    def to_pose(J, E):
        """A Jacobian over MuJoCo's 33 velocity coordinates as one over the 33 pose coordinates x:
        the pelvis's yaw, pitch and roll (E, euler_rates) in place of its angular velocity."""
        out = np.array(J, dtype=float)
        out[..., 3:6] = J[..., 3:6] @ E
        return out

    def clearances(self, d, carry, groups=None):
        """Smallest distance (m) in each collision group (the horizon when nothing is close), and the
        closest pair's witness points, each fixed in its body's frame, with the separating
        direction: moving the bodies by dq changes the distance by n . (dp_b - dp_a).
        The carried shot's witness point rides with the hand. groups: default the collision groups
        (self.groups); solve_stance's are self.grip_groups."""
        m = self.m
        groups = self.groups if groups is None else groups
        out = np.full(len(groups), self.horizon)
        witness = [None] * len(groups)
        if carry:
            d.geom_xpos[self.shot_geom] = self.shot_point(d)
            d.geom_xmat[self.shot_geom] = np.eye(3).ravel()
        pos, rb = d.geom_xpos, m.geom_rbound
        fromto = np.zeros(6)
        for i, (name, ga, gb, _) in enumerate(groups):
            if name == "shot-body" and not carry:
                continue
            gap = np.linalg.norm(pos[ga] - pos[gb], axis=1) - rb[ga] - rb[gb]
            best = None
            for j in np.nonzero(gap < self.horizon)[0]:
                dist = mujoco.mj_geomDistance(m, d, int(ga[j]), int(gb[j]), self.horizon, fromto)
                if dist < out[i]:
                    out[i], best = dist, (int(ga[j]), int(gb[j]), fromto.copy())
            if best is None:
                continue
            g1, g2, seg = best
            n = seg[3:] - seg[:3]
            length = np.linalg.norm(n)
            if length < 1e-9:
                continue
            n = n / length if out[i] >= 0 else -n / length
            ends = []
            for g, point in ((g1, seg[:3]), (g2, seg[3:])):
                body = self.wrist if g == self.shot_geom else int(m.geom_bodyid[g])
                rot = d.xmat[body].reshape(3, 3)
                ends += [body, rot.T @ (point - d.xpos[body]), point]
            witness[i] = (n, *ends)
        return out, witness


    # ---------------------------------------------------------------- equations of motion
    def inverse(self, q, v, a, skip_position=False):
        """Inverse dynamics at qpos q with velocity v and acceleration a (33 each) in self.d: the
        generalized force (33) the floor, the hand's push and the motors must supply."""
        tm, d = self, self.d
        if not skip_position:
            d.qpos[:] = q
        d.qvel[:] = 0.0
        d.qvel[tm.dofs] = v
        d.qacc[:] = 0.0
        d.qacc[tm.dofs] = a
        if skip_position:
            mujoco.mj_inverseSkip(tm.m, d, mujoco.mjtStage.mjSTAGE_POS, 1)
        else:
            mujoco.mj_inverse(tm.m, d)
        return d.qfrc_inverse[tm.dofs].copy()

    def contact_terms(self, f, lam=None, corner_jacobians=False, push_world=None):
        """At the kinematics in self.d: generalized force of the floor and hand pushes, and their parts.
        f: the sole points' forces (in units of the total weight); the hand pushes the shot with
        the cradle walls (lam, in shot weights, along normals) or with a fixed world force push_world
        (N: a shot simply held, -m_s g).

        Each foot's point forces act as one wrench at the foot body (force sum, moment sum
        r x f): J_c^T f = Jp^T f + Jr^T (r x f) with r the point's offset. The point Jacobians
        J_c = Jp - [r]x Jr themselves are only built when asked for."""
        tm, d = self, self.d
        forces = f * tm.weight
        pts = tm.corners(d)
        term = np.zeros(NX)
        parts = {}
        jc = np.zeros((self.nc, 3, NX)) if corner_jacobians else None
        for half, body in ((slice(0, self.per_foot), tm.corner_body[0]), (slice(self.per_foot, self.nc), tm.corner_body[self.per_foot])):
            jp, jr = tm.body_jacobians(d, body)
            r, fh = pts[half] - d.xpos[body], forces[half]
            moment = np.array([r[:, 1] @ fh[:, 2] - r[:, 2] @ fh[:, 1], r[:, 2] @ fh[:, 0] - r[:, 0] @ fh[:, 2],
                               r[:, 0] @ fh[:, 1] - r[:, 1] @ fh[:, 0]])
            term -= jp.T @ fh.sum(axis=0) + jr.T @ moment
            if corner_jacobians:
                for c, (x, y, z) in zip(range(half.start, half.stop), r):
                    jc[c] = jp - np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]) @ jr
        parts["jc"] = jc
        if lam is not None or push_world is not None:
            rot = d.xmat[tm.wrist].reshape(3, 3).copy()
            ps = tm.shot_point(d)
            js = tm.point_jacobian(d, ps, tm.wrist)
            push = rot @ (tm.normals.T @ (lam * tm.shot_weight)) if lam is not None else np.asarray(push_world, dtype=float)
            term += js.T @ push
            parts.update(js=js, rot=rot, ps=ps, push=push)
        return term, parts

    def scale(self, res, tau):
        """Equation-of-motion residual res (N, N m) with motor torques tau (per tau_max), in the rows'
        units: the floating base's per total weight, each joint's per its tau_max."""
        tm = self
        out = res.copy()
        out[6:] -= tau * tm.tau_max
        out[:6] /= tm.weight
        out[6:] /= tm.tau_max
        return out

    def pose_columns(self, x, v, a, forces, lam, h, push_world=None):
        """Derivative (33 x 33) of inverse dynamics plus contact terms (contact_terms) with respect
        to a knot's own pose at fixed v and a: the one finite difference left, central with
        step h. Moving the whole robot changes neither, so the pelvis x, y,
        z columns are zero; of the contact terms only the parts a coordinate moves are recomputed:
        a foot's point forces (N) as one wrench at its body, the cradle's push at the shot, each
        applied by MuJoCo (mj_applyFT)."""
        tm, m, d = self, self.m, self.d
        d.qvel[:] = 0.0
        d.qvel[tm.dofs] = v
        d.qacc[:] = 0.0
        d.qacc[tm.dofs] = a
        feet = [(tm.corner_body[0], slice(0, self.per_foot)), (tm.corner_body[self.per_foot], slice(self.per_foot, self.nc))]
        totals = [-forces[half].sum(axis=0) for _, half in feet]
        walls = None if lam is None else tm.normals.T @ (lam * tm.shot_weight)     # the push in the hand's frame
        qfrc, still = np.zeros(m.nv), np.zeros(3)
        out = np.zeros((NX, NX))
        for i in range(3, NX):
            sides = []
            for step in (h, -h):
                x_ = x.copy()
                x_[i] += step
                d.qpos[:] = tm.qpos(x_)
                mujoco.mj_inverse(m, d)
                qfrc[:] = d.qfrc_inverse
                for foot, (body, half) in enumerate(feet):
                    if self.moves[foot][i]:
                        r = tm.corner_local[half] @ d.xmat[body].reshape(3, 3).T
                        mujoco.mj_applyFT(m, d, totals[foot], -np.cross(r, forces[half]).sum(axis=0),
                                          d.xpos[body], body, qfrc)
                if (walls is not None or push_world is not None) and self.moves[2][i]:
                    push = d.xmat[tm.wrist].reshape(3, 3) @ walls if walls is not None else push_world
                    mujoco.mj_applyFT(m, d, push, still, tm.shot_point(d), tm.wrist, qfrc)
                sides.append(qfrc[tm.dofs])
            out[:, i] = (sides[0] - sides[1]) / (2 * h)
        return out

    # ------------------------------------------------------------------ a still stance
    def static_rows(self, x, tau, f, kt, mu, margin, h, want_jac, push_world=None, lam=None):
        """A pose x held still (v = a = 0) on flat soles, with torques tau (per tau_max) and sole-point
        forces f (in units of the total weight); the shot in the cradle walls (lam: the trajectory
        optimization's start hold), simply held (push_world = -m_s g) or not in the hand. Rows:
        equations of motion (33), the shot's balance (3, walls only), friction (mu, one per sole
        point), the centre-of-pressure rows margin (Soles.margin_rows). The caller holds the soles
        flat on the floor (FLAT_POINTS at z = 0, so every sole point touches it and may push). kt:
        the pose's kinematic terms (JPv, and Jrw with walls). The Jacobian's columns: x (33), tau
        (27), f (3 per point), lam (with walls). Its rows for the equations of motion with respect
        to the pose are pose_columns' (h: its step; v = a = 0 whatever the pose); the shot's balance
        turns with the hand."""
        tm = self
        still = np.zeros(NX)
        base = self.inverse(tm.qpos(x), still, still)
        term, parts = self.contact_terms(f, lam, push_world=push_world)
        main = self.scale(base + term, tau)
        if lam is not None:
            main = np.r_[main, (tm.shot_mass * (-tm.gravity) - parts["push"]) / tm.shot_weight]
        fz = f[:, 2]
        values = np.r_[main, f[:, 0] ** 2 + f[:, 1] ** 2 - (mu * fz) ** 2, margin @ fz]
        if not want_jac:
            return values, None
        shot_rows = 3 if lam is not None else 0
        nw = len(tm.normals) if lam is not None else 0
        jac = np.zeros((len(values), NX + BODY + 3 * self.nc + nw))
        scale = np.r_[np.full(6, 1.0 / tm.weight), 1.0 / tm.tau_max]
        jac[:NX, :NX] = scale[:, None] * self.pose_columns(x, still, still, f * tm.weight, lam, h, push_world)
        if lam is not None:
            jac[NX:NX + 3, :NX] = skew(parts["push"]) @ kt["Jrw"] / tm.shot_weight
        jac[6:NX, NX:NX + BODY] = -np.eye(BODY)
        fo = NX + BODY
        for c in range(self.nc):
            jac[:NX, fo + 3 * c:fo + 3 * c + 3] = -(kt["JPv"][c].T * tm.weight) * scale[:, None]
        if lam is not None:
            lo = fo + 3 * self.nc
            dirs = parts["rot"] @ tm.normals.T * tm.shot_weight
            jac[:NX, lo:lo + nw] = (parts["js"].T @ dirs) * scale[:, None]
            jac[NX:NX + 3, lo:lo + nw] = -dirs / tm.shot_weight
        for c in range(self.nc):
            jac[NX + shot_rows + c, fo + 3 * c:fo + 3 * c + 3] = [2 * f[c, 0], 2 * f[c, 1], -2 * mu ** 2 * fz[c]]
        first = NX + shot_rows + self.nc
        for row, coef in enumerate(margin):
            jac[first + row, fo + 2:fo + 3 * self.nc:3] = coef
        return values, jac


FOOT_WEIGHTS = np.array([0.01, 0.01, 0.0, 1.0, 1.0, 0.1])   # static_forces: each foot's force (x, y, z; N^2) and
TORQUE_WEIGHT, SPREAD_WEIGHT = 1e-4, 1e-8                    # moment about its sole centre (N^2 m^2); the torques; the spread


def static_forces(J, points, centers, need, per_foot, active=None):
    """The floor's forces f (n, 3; N) on the sole points and the joint torques tau that together supply
    need, the generalized force (6 + m: the floating base's, then the joints') that holds the robot
    (inverse dynamics plus the hand's load): the floating base's share comes from the floor alone,
    (J^T f)_base = need_base, and tau = need_joints - (J^T f)_joints. Among all such forces each foot
    pushes as nearly as it can straight down through the middle of its sole: least squares of its
    sideways force, its moments about its sole centre and its twist about the vertical (FOOT_WEIGHTS),
    of the torques (TORQUE_WEIGHT), and of the point forces themselves (SPREAD_WEIGHT: a foot's load
    spread over its points). A point can only push: while one would pull, the most pulling one lets
    go (carries nothing) and the rest are solved again.
    J: (n, 3, 6 + m) the points' Jacobians; points: (n, 3) their world positions, the left foot's
    first, per_foot each; centers: (2, 3) each foot's sole centre (world); active: the points that may
    push (default all)."""
    n = len(points)
    on = np.ones(n, dtype=bool) if active is None else np.array(active, dtype=bool)
    gen = J.transpose(2, 0, 1).reshape(J.shape[2], 3 * n)         # J^T f = gen @ f
    W = np.zeros((12, 3 * n))                                     # each foot's force and moment about its centre
    for foot in (0, 1):
        for c in range(foot * per_foot, (foot + 1) * per_foot):
            W[6 * foot:6 * foot + 3, 3 * c:3 * c + 3] = np.eye(3)
            W[6 * foot + 3:6 * foot + 6, 3 * c:3 * c + 3] = skew(points[c] - centers[foot])
    weights = np.tile(FOOT_WEIGHTS, 2)
    f = np.zeros(3 * n)
    while True:
        cols = np.repeat(on, 3)
        Wc, base, act = W[:, cols], gen[:6, cols], gen[6:, cols]
        H = Wc.T @ (weights[:, None] * Wc) + TORQUE_WEIGHT * act.T @ act + SPREAD_WEIGHT * np.eye(int(cols.sum()))
        kkt = np.block([[H, base.T], [base, np.zeros((6, 6))]])
        rhs = np.r_[TORQUE_WEIGHT * act.T @ need[6:], need[:6]]
        # Three collinear points on a toe edge cannot supply all six base wrench components.
        if base.shape[1] < base.shape[0] or np.linalg.matrix_rank(base) < base.shape[0]:
            sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        else:
            sol = np.linalg.solve(kkt, rhs)
        f[:] = 0.0
        f[cols] = sol[:int(cols.sum())]
        fz = np.where(on, f[2::3], 0.0)
        if fz.min() >= 0.0 or on.sum() <= 3:
            break
        on[int(np.argmin(fz))] = False
    return f.reshape(n, 3), need[6:] - gen[6:] @ f


def hold_torques(statics, model, d, with_shot):
    """static_forces for the robot in the state d of the full physics model (its contacts ignored): the
    bias forces of that state (gravity, and the velocity terms), with the shot's weight at the right
    hand site when with_shot. statics: the StanceModel of model. Returns (f (n, 3) N, tau (nu,) N m for
    every motor; the fingers just carry their own weight)."""
    need = d.qfrc_bias.copy()
    if with_shot:
        jac = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, d, jac, None, statics.kin.right_hand_site_id)
        need += -jac.T @ (statics.shot_mass * model.opt.gravity)
    P = statics.soles.points_world(d)
    J = np.concatenate([statics.point_jacobians(d, statics.corner_body[feet.start], P[feet.start:feet.stop])
                        for feet in statics.soles.feet()])
    centers = np.array([statics.soles.center_world(d, side) for side in SIDES])
    f, tau_body = static_forces(J, P, centers, need[statics.dofs], statics.per_foot)
    tau = need[statics.kin.act_dof_adr]
    tau[:BODY] = tau_body
    return f, tau


class StanceSolution:
    """Result of solve_stance. Angles in radians, positions in metres, forces in N, torques in N m.

    q: full actuated-joint target vector (nu,); base_qpos: floating base [x, y, z, qw, qx, qy, qz]
    with the soles on z = 0; support_ratio: share of the weight on the left foot; com_xy: the
    whole-body CoM (with the shot at the hand, when held) on the floor; com_target_xy: the blend of
    the sole centres by support_ratio (where the CoM is when each foot pushes through its middle);
    sole_centers: side -> world sole centre; foot_tilt_deg: side -> foot z-axis angle from vertical;
    max_joint_change_rad: largest leg |q - q_prior|; q_prior: the human prior; tau: the 27 body
    motors' static torques; forces: the sole points' forces (StanceModel points, left foot first);
    palm_tilt_deg: the hand's tilt from the grip (with the grip); with_shot: the shot was held."""

    def __init__(self, q, base_qpos, support_ratio, com_xy, com_target_xy, sole_centers, foot_tilt_deg,
                 max_joint_change_rad, success, message="", q_prior=None, tau=None, forces=None,
                 palm_tilt_deg=None, with_shot=True):
        self.q = q
        self.base_qpos = base_qpos
        self.support_ratio = support_ratio
        self.com_xy = com_xy
        self.com_target_xy = com_target_xy
        self.sole_centers = sole_centers
        self.foot_tilt_deg = foot_tilt_deg
        self.max_joint_change_rad = max_joint_change_rad
        self.success = success
        self.message = message
        self.q_prior = q_prior
        self.tau = tau
        self.forces = forces
        self.palm_tilt_deg = palm_tilt_deg
        self.with_shot = with_shot

    @property
    def com_error_m(self):
        return float(np.linalg.norm(self.com_xy - self.com_target_xy))


def _wrap(angle):
    return math.remainder(angle, 2 * math.pi)


class StanceProblem:
    """The nearest stance that holds still, in cyipopt's problem form (see solve_stance). Variables:
    the pose x (33; the joints that are not free are held at the prior by their bounds), the 27 body
    motors' torques (per tau_max) and the sole points' forces (per total weight)."""

    def __init__(self, sm, x_prior, weights, share, with_shot, grip, feet, max_tilt_deg, place, yaw_prior,
                 share_band=None):
        self.sm, self.x_prior, self.wp = sm, x_prior, weights
        self.share, self.share_band, self.grip, self.feet, self.max_tilt_deg = share, share_band, grip, feet, max_tilt_deg
        self.place, self.yaw_prior = place, yaw_prior
        self.n = NX + BODY + 3 * sm.nc
        self.push = -sm.shot_mass * sm.gravity if with_shot else None      # the hand holding the shot up
        self.total = 1.0 if with_shot else sm.robot_mass / (sm.robot_mass + sm.shot_mass)   # the floor's load
        self.margin = sm.soles.margin_rows(STILL_MARGIN_M)
        self.slices = [slice(f.start, f.stop) for f in sm.soles.feet()]
        self.flat = [s.start + sm.points.index(name) for s in self.slices for name in FLAT_POINTS]
        self.clear = list(range(len(sm.grip_groups))) if grip else []
        self._z = None
        g = self._evaluate(np.r_[x_prior, np.zeros(BODY + 3 * sm.nc)])[0]
        static = NX + sm.nc + len(self.margin)
        lo = np.r_[np.zeros(NX), np.full(sm.nc, -BIG), np.zeros(len(self.margin))]
        hi = np.r_[np.zeros(NX + sm.nc), np.full(len(self.margin), BIG)]
        n_share = 2 if share_band is not None else 1
        rest = len(g) - static - len(self.clear) - (2 if max_tilt_deg is not None else 0) - n_share
        share_lo = np.array([0.0, -BIG]) if share_band is not None else np.array([0.0])
        share_hi = np.array([BIG, 0.0]) if share_band is not None else np.array([0.0])
        self.cl = np.r_[lo, np.zeros(rest), np.zeros(2 if max_tilt_deg is not None else 0),
                        np.full(len(self.clear), GRIP_CLEARANCE_M), share_lo]
        self.cu = np.r_[hi, np.zeros(rest), np.full(2 if max_tilt_deg is not None else 0, BIG),
                        np.full(len(self.clear), BIG), share_hi]
        self.m = len(self.cl)

    def _heading(self, d, body, E):
        """A body's heading (its x axis in the floor plane) and its derivative (pose coordinates)."""
        ax, Jax = self._axis(d, body, 0, E)
        return math.atan2(ax[1], ax[0]), (ax[0] * Jax[1] - ax[1] * Jax[0]) / (ax[0] ** 2 + ax[1] ** 2)

    def _axis(self, d, body, k, E):
        """A body's axis k (world) and its derivative (3 x 33 pose coordinates): d axis = w x axis."""
        axis = d.xmat[body].reshape(3, 3)[:, k].copy()
        _, jr = self.sm.body_jacobians(d, body)
        return axis, self.sm.to_pose(-skew(axis) @ jr, E)

    def _evaluate(self, z):
        """Constraint values and Jacobian, objective and gradient at z (cached)."""
        if self._z is not None and np.array_equal(z, self._z):
            return self._out
        sm, n, w = self.sm, self.n, STANCE_WEIGHTS
        x, tau, f = z[:NX], z[NX:NX + BODY], z[NX + BODY:].reshape(sm.nc, 3)
        pose = lambda rows: np.c_[np.atleast_2d(rows), np.zeros((len(np.atleast_2d(rows)), n - NX))]
        d = sm.fk(x, com=True)
        E = sm.euler_rates(x)
        P = sm.corners(d)
        JPv = np.concatenate([sm.point_jacobians(d, sm.corner_body[s.start], P[s]) for s in self.slices])
        JP = sm.to_pose(JPv, E)
        static, J_static = sm.static_rows(x, tau, f, {"JPv": JPv}, STILL_FRICTION, self.margin, FD_STEP,
                                          True, self.push)
        g, J = [static, P[self.flat, 2]], [J_static, pose(JP[self.flat, 2])]      # the soles flat on the floor
        if self.feet is not None:                                                  # at their spots and headings
            for side in SIDES:
                body = sm.soles.body[side]
                toe = sm.soles.toe_world(d, side)
                heading, Jh = self._heading(d, body, E)
                g += [toe[:2] - self.feet[side]["anchor"], [_wrap(heading - self.feet[side]["yaw"])]]
                J += [pose(sm.to_pose(sm.point_jacobians(d, body, toe)[0], E)[:2]), pose(Jh)]
        if self.max_tilt_deg is not None:                                          # the trunk upright
            for body in (sm.pelvis, sm.torso):
                axis, Jz = self._axis(d, body, 2, E)
                g.append([axis[2] - math.cos(math.radians(self.max_tilt_deg))])
                J.append(pose(Jz[2]))
        if self.clear:                                                             # the shot and hand clear the body
            dist, witness = sm.clearances(d, True, sm.grip_groups)
            for i in self.clear:
                row = np.zeros(NX)
                if witness[i] is not None:
                    normal, ba, _, pa, bb, _, pb = witness[i]
                    row = sm.to_pose(normal @ (sm.point_jacobians(d, bb, pb)[0] - sm.point_jacobians(d, ba, pa)[0]), E)
                g.append([dist[i]])
                J.append(pose(row))
        fz = NX + BODY + 2                                                         # the left foot's share
        if self.share_band is None:
            share_row = np.zeros(n)
            share_row[fz:fz + 3 * sm.per_foot:3], share_row[fz + 3 * sm.per_foot::3] = 1.0 - self.share, -self.share
            g.append([float(share_row @ z)])
            J.append(share_row[None])
        else:
            for bound in self.share_band:
                row = np.zeros(n)
                row[fz:fz + 3 * sm.per_foot:3], row[fz + 3 * sm.per_foot::3] = 1.0 - bound, -bound
                g.append([float(row @ z)])
                J.append(row[None])
        # objective: sum of squared residuals r (weights included) with their Jacobians R
        r, R = [self.wp * (x - self.x_prior)], [pose(np.diag(self.wp))]
        if self.share_band is not None:                                            # pull toward preferred share
            pref = np.zeros(n)
            pref[fz:fz + 3 * sm.per_foot:3] = w["share"] * (1.0 - self.share) / self.total
            pref[fz + 3 * sm.per_foot::3] = -w["share"] * self.share / self.total
            r.append([float(pref @ z)])
            R.append(pref[None])
        axis, Jz = self._axis(d, sm.pelvis, 2, E)
        r.append(w["level"] * axis[:2])
        R.append(pose(w["level"] * Jz[:2]))
        if self.grip:                                                              # palm up under the shot
            rot = d.xmat[sm.wrist].reshape(3, 3)
            _, jr = sm.body_jacobians(d, sm.wrist)
            up = np.array([0.0, 0.0, 1.0])
            r.append(w["palm"] * (rot.T @ up - GRIP_UP))
            R.append(pose(w["palm"] * sm.to_pose(rot.T @ skew(up) @ jr, E)))
        if self.feet is None:                                                      # the feet near the prior's spots
            for side in SIDES:
                body = sm.soles.body[side]
                center = sm.soles.center_world(d, side)
                heading, Jh = self._heading(d, body, E)
                r += [w["placement"] * (center[:2] - self.place[side]), [w["yaw"] * _wrap(heading - self.yaw_prior[side])]]
                R += [pose(w["placement"] * sm.to_pose(sm.point_jacobians(d, body, center)[0], E)[:2]), pose(w["yaw"] * Jh)]
        for foot, (side, s) in enumerate(zip(SIDES, self.slices)):                # each foot pushes through its middle
            load = self.total * (0.5 if self.share_band is not None else (self.share if foot == 0 else 1.0 - self.share))
            if load <= 1e-9:
                continue
            offset = (sm.corner_local[s, :2] - sm.soles.center[side][:2]) / load
            Jc = np.zeros((2, n))
            Jc[:, NX + BODY + 3 * s.start + 2:NX + BODY + 3 * s.stop:3] = w["centre"] * offset.T
            r.append(w["centre"] * f[s, 2] @ offset)
            R.append(Jc)
        Js = np.zeros((3 * sm.nc, n))
        Js[:, NX + BODY:] = w["spread"] * np.eye(3 * sm.nc)
        r.append(w["spread"] * f.ravel())
        R.append(Js)
        r, R = np.concatenate([np.ravel(v) for v in r]), np.vstack(R)
        self._z = z.copy()
        self._out = (np.concatenate([np.ravel(v) for v in g]), np.vstack(J), float(r @ r), 2.0 * R.T @ r, R)
        return self._out

    def objective(self, z):
        return self._evaluate(z)[2]

    def gradient(self, z):
        return self._evaluate(z)[3]

    def constraints(self, z):
        return self._evaluate(z)[0]

    def jacobian(self, z):
        return self._evaluate(z)[1].ravel()

    def jacobianstructure(self):
        return np.repeat(np.arange(self.m), self.n), np.tile(np.arange(self.n), self.m)

    def hessianstructure(self):
        return np.tril_indices(self.n)

    def hessian(self, z, lagrange, obj_factor):
        """Gauss-Newton: the objective's 2 R^T R (it is a sum of squares); the constraints' curvature
        is left out (their multipliers stay small next to the objective's weights)."""
        R = self._evaluate(z)[4]
        return (obj_factor * 2.0 * R.T @ R)[np.tril_indices(self.n)]

    def violation(self, z):
        g = self.constraints(z)
        return float(np.max(np.r_[self.cl - g, g - self.cu, 0.0]))


def solve_stance(statics, prior, share=0.5, spacing=1.0, leg_margin=0.06, grip=False, with_shot=True,
                 pelvis_yaw=None, feet=None, max_tilt_deg=None, torque_fraction=0.7, start=None,
                 share_band=None, free_upper=False):
    """The stance nearest a human prior that holds still in the static model (StanceModel.static_rows:
    the equations of motion at rest with the floor's point forces, each within friction, the centre
    of pressure inside each sole, the motors within torque_fraction of their limits), with both soles
    flat on the floor and share (or a share inside share_band, pulled toward share) of the weight on
    the left foot. Free: the floating base and the 12 leg joints, with grip the throwing arm, and with
    free_upper the torso and arms; every other joint stays as in the prior. Nearest is
    the prior's joints (STANCE_WEIGHTS), the pelvis level, each foot pushing through the middle of its
    sole, and with grip the palm up (GRIP_UP, the cupped hand tipped into the finger corner so the free
    shot stays in it) with the shot and the hand clear of the body.
    statics: the StanceModel; prior: the prior's full qpos, grounded (its fingers and the shot stay);
    feet: {side: {"anchor": toe xy, "yaw": rad}} holds each foot's toe (Soles.toe) and heading there;
    without, the feet stay near where the prior puts them, their spacing scaled by spacing;
    pelvis_yaw: the pelvis's heading (rad); max_tilt_deg: the pelvis and torso within this of upright;
    with_shot False: no shot in the hand (the robot alone, the arm as posed); start: the qpos to start
    from (default the prior). Several starts of the wrist roll (it turns nearly a full circle) when the
    grip is not found at once."""
    import cyipopt
    sm = statics
    sm.template = np.array(prior, dtype=float).copy()
    grip = grip and with_shot
    x_prior = sm.pose(sm.template)
    x_start = sm.pose(np.asarray(prior if start is None else start, dtype=float))
    x_start[3] = x_prior[3] + _wrap(x_start[3] - x_prior[3])
    arm = [6 + sm.names.index(name) for name in ARM + WRIST]
    free = np.zeros(NX, dtype=bool)
    free[:18] = True                                          # the base and the legs
    margin = np.full(NX, leg_margin)
    if free_upper:
        free[18:] = True
        margin[18:] = ARM_MARGIN_RAD
    if grip:
        free[arm] = True
        margin[arm] = ARM_MARGIN_RAD
    weights = np.zeros(NX)
    weights[6:18] = STANCE_WEIGHTS["prior"]
    if free_upper:
        weights[18:] = STANCE_WEIGHTS["upper_prior"]
    if grip:
        weights[arm] = [STANCE_WEIGHTS["arm_prior"]] * len(ARM) + [STANCE_WEIGHTS["wrist_prior"]] * len(WRIST)
    lo = np.r_[-BIG, -BIG, -BIG, -BIG, -0.6, -0.6, sm.q_lo + margin[6:]]
    hi = np.r_[BIG, BIG, BIG, BIG, 0.6, 0.6, sm.q_hi - margin[6:]]
    lo[6:][~free[6:]] = hi[6:][~free[6:]] = x_prior[6:][~free[6:]]
    if pelvis_yaw is not None:
        lo[3] = hi[3] = x_prior[3] + _wrap(pelvis_yaw - x_prior[3])
    d = sm.fk(x_prior)
    place = {side: sm.soles.center_world(d, side)[:2].copy() for side in SIDES}
    middle = 0.5 * (place["left"] + place["right"])
    place = {side: middle + spacing * (xy - middle) for side, xy in place.items()}
    yaw_prior = {side: heading(d.xmat[sm.soles.body[side]].reshape(3, 3)) for side in SIDES}
    problem = StanceProblem(sm, x_prior, weights, share, with_shot, grip, feet, max_tilt_deg, place, yaw_prior,
                            share_band=share_band)
    f_hi = np.tile([2.0, 2.0, 3.0], sm.nc)
    z_lo = np.r_[lo, np.full(BODY, -torque_fraction), -f_hi * np.tile([1.0, 1.0, 0.0], sm.nc)]
    z_hi = np.r_[hi, np.full(BODY, torque_fraction), f_hi]
    starts = [x_start]
    if grip:                                                  # the wrist roll's other branches
        roll = 6 + sm.names.index(WRIST[0])
        for value in (x_prior[roll], lo[roll], hi[roll]):
            if all(abs(value - other[roll]) > 1e-9 for other in starts):
                other = x_start.copy()
                other[roll] = value
                starts.append(other)
    best = None
    for x0 in starts:
        x0 = np.clip(x0, lo, hi)
        z0 = np.r_[x0, _static_start(sm, x0, problem.push, torque_fraction)]
        nlp = cyipopt.Problem(n=problem.n, m=problem.m, problem_obj=problem, lb=z_lo, ub=z_hi, cl=problem.cl, cu=problem.cu)
        for key, value in {"tol": 1e-8, "max_iter": 200,
                           "mu_strategy": "adaptive", "nlp_scaling_method": "gradient-based",
                           "print_level": 0, "sb": "yes"}.items():
            nlp.add_option(key, value)
        z, info = nlp.solve(z0)
        ok = int(info["status"]) in (0, 1) and problem.violation(z) < 1e-6
        palm = None
        if grip:
            rot = sm.fk(z[:NX]).xmat[sm.wrist].reshape(3, 3)
            palm = float(np.degrees(np.arccos(np.clip(rot[2] @ GRIP_UP, -1.0, 1.0))))
        candidate = (ok, -problem.objective(z), z, info, palm)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
        if ok and (palm is None or palm < 5.0):
            break
    ok, _, z, info, palm = best
    x = z[:NX]
    qpos = sm.qpos(x)
    d = sm.fk(x, com=True)
    qpos[2] -= sm.soles.lowest(sm.m, d)                       # exactly on the floor
    d = sm.fk(sm.pose(qpos), com=True)
    robot = d.subtree_com[sm.pelvis].copy()
    com = ((sm.robot_mass * robot + sm.shot_mass * sm.shot_point(d)) / (sm.robot_mass + sm.shot_mass)
           if with_shot else robot)
    centers = {side: sm.soles.center_world(d, side).copy() for side in SIDES}
    q, q_prior = prior[sm.kin.act_qpos_adr].copy(), prior[sm.kin.act_qpos_adr].copy()
    q[:BODY] = x[6:]
    forces = z[NX + BODY:].reshape(sm.nc, 3) * sm.weight
    solved_share = (share if share_band is None
                    else float(forces[:sm.per_foot, 2].sum() / max(forces[:, 2].sum(), 1e-9)))
    message = info["status_msg"].decode() if isinstance(info["status_msg"], bytes) else str(info["status_msg"])
    return StanceSolution(
        q=q, base_qpos=qpos[0:7].copy(), support_ratio=solved_share, com_xy=com[:2].copy(),
        com_target_xy=solved_share * centers["left"][:2] + (1.0 - solved_share) * centers["right"][:2],
        sole_centers=centers,
        foot_tilt_deg={side: float(np.degrees(np.arccos(np.clip(d.xmat[sm.soles.body[side]][8], -1.0, 1.0))))
                       for side in SIDES},
        max_joint_change_rad=float(np.abs(q[LEG_INDICES] - q_prior[LEG_INDICES]).max()), success=bool(ok),
        message=message, q_prior=q_prior, tau=z[NX:NX + BODY] * sm.tau_max,
        forces=forces, palm_tilt_deg=palm, with_shot=with_shot)


def _static_start(sm, x, push, torque_fraction):
    """Torques (per tau_max, clipped) and sole-point forces (per total weight) that hold pose x as
    nearly as it can be held (static_forces), as a start for solve_stance."""
    still = np.zeros(NX)
    need = sm.inverse(sm.qpos(x), still, still) + sm.contact_terms(np.zeros((sm.nc, 3)), push_world=push)[0]
    _, parts = sm.contact_terms(np.zeros((sm.nc, 3)), corner_jacobians=True)
    centers = np.array([sm.soles.center_world(sm.d, side) for side in SIDES])
    f, tau = static_forces(parts["jc"], sm.corners(sm.d), centers, need, sm.per_foot)
    return np.r_[np.clip(tau / sm.tau_max, -torque_fraction, torque_fraction), (f / sm.weight).ravel()]


def apply_stance(model, data, kin, solution):
    """Put the robot at a solved stance (base and joints, at rest) and run mj_forward."""
    data.qpos[0:7] = solution.base_qpos
    kin.set_actuated_q(solution.q)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def foot_targets(soles, d):
    """Where both feet are now, as solve_stance's feet: {side: {"anchor": toe xy, "yaw": heading}}."""
    return {side: {"anchor": soles.toe_world(d, side)[:2].copy(), "yaw": heading(d.xmat[soles.body[side]].reshape(3, 3))}
            for side in SIDES}


ANKLES = {"left": (4, 5), "right": (10, 11)}   # each foot's ankle (pitch, roll) actuator indices


def ankle_feedback(data, soles, err, err_v, shares, gains, tau, can=None):
    """Centre-of-mass feedback through the ankles, added to tau: an ankle moves its foot's centre of
    pressure, which pushes the CoM back toward its reference, in the foot's own frame (pitch fore and
    aft, roll sideways). It can only do so in proportion to the load on that foot, so each foot gets
    2 x its share of the weight times the gains (equal shares: the full gain on each foot).
    err, err_v: the CoM's horizontal error and its rate (measured minus reference, world xy); shares:
    {side: share of the weight}; gains: the controller's balance gains (standing_sagittal, ankle_roll);
    can: {side: (pitch, roll)}, the directions a foot may push along (default: both)."""
    for side, (pitch, roll) in ANKLES.items():
        flat = 2.0 * shares[side]
        rot = data.xmat[soles.body[side]].reshape(3, 3)[:2, :2]
        e, v = rot.T @ err, rot.T @ err_v
        can_pitch, can_roll = (True, True) if can is None else can[side]
        if can_pitch:
            tau[pitch] += flat * (gains["standing_sagittal"]["kp"] * e[0] + gains["standing_sagittal"]["kd"] * v[0])
        if can_roll:
            tau[roll] -= flat * (gains["ankle_roll"]["kp"] * e[1] + gains["ankle_roll"]["kd"] * v[1])
    return tau


def format_report(solution, joint_names):
    """Human-readable summary of a stance solve: residuals and per-joint changes."""
    lines = [f"Stance solve: {'OK' if solution.success else 'NOT CONVERGED'} ({solution.message})",
             f"  shot in the hand: {'yes' if solution.with_shot else 'no (robot alone)'}",
             f"  support_ratio (weight on left foot) = {solution.support_ratio:.2f}",
             f"  CoM xy = {np.round(solution.com_xy, 4)}  target = {np.round(solution.com_target_xy, 4)}"
             f"  error = {1000 * solution.com_error_m:.1f} mm",
             f"  pelvis z = {solution.base_qpos[2]:.3f} m"]
    for side in SIDES:
        c = solution.sole_centers[side]
        lines.append(f"  {side:5s} sole centre = ({c[0]:+.3f}, {c[1]:+.3f}, {1000 * c[2]:+.1f} mm), "
                     f"tilt = {solution.foot_tilt_deg[side]:.2f} deg")
    lines.append("  joint changes vs prior (every joint that moved more than 0.1 deg):")
    for i in range(len(solution.q)):
        d = np.degrees(solution.q[i] - solution.q_prior[i])
        if abs(d) <= 0.1:
            continue
        lines.append(f"    {joint_names[i]:26s} {solution.q_prior[i]:+.3f} -> {solution.q[i]:+.3f} rad ({d:+6.1f})")
    return "\n".join(lines)


def solved_summary(ctrl, solution):
    """Read-only facts of a solved pose, written into its waypoint for the explorer:
    world yaw (deg, 0 = facing the sector) of the pelvis, chest and each foot, and the
    left-foot weight share. The controller ignores this entry."""
    apply_stance(ctrl.model, ctrl.data, ctrl.kinematics, solution)
    yaw = lambda body: round(float(np.degrees(heading(ctrl.data.xmat[body].reshape(3, 3)))), 1)
    out = {"pelvis_yaw_deg": yaw(ctrl.kinematics.pelvis_id), "chest_yaw_deg": yaw(ctrl.statics.torso)}
    for side in SIDES:
        out[f"{side}_foot_yaw_deg"] = yaw(ctrl.soles.body[side])
    out["left_share"] = round(float(solution.support_ratio), 3)
    return out


def solved_entries(ctrl):
    """One read-only "solved" entry per waypoint, after ctrl.reset(params).

    Every entry has "posture": all 51 actuated joints (rad) the controller actually targets at
    that waypoint, with inherited values filled in. "stance_solved" says whether that posture
    came out of the stance solve: only waypoint 0 can (the pose, when balance_solve.on). It then
    also carries the world yaws, left-foot share and floating base ("base_pos" [x, y, z] m,
    "base_quat" [w, x, y, z]). Later waypoints are not solved: their posture is just the raw
    targets resolved over earlier waypoints."""
    saved_qpos, saved_qvel = ctrl.data.qpos.copy(), ctrl.data.qvel.copy()
    entries = []
    for i, wp in enumerate(ctrl.trajectory_waypoints):
        solution = ctrl.stance_solution if i == 0 else None
        q = solution.q if solution is not None else wp["q"]
        posture = {name: round(float(q[j]), 4) for j, name in enumerate(ctrl.joint_names)}
        if solution is None:
            entries.append({"stance_solved": False, "posture": posture})
            continue
        entry = {"stance_solved": True, **solved_summary(ctrl, solution)}
        entry["base_pos"] = [round(float(v), 4) for v in solution.base_qpos[0:3]]
        entry["base_quat"] = [round(float(v), 5) for v in solution.base_qpos[3:7]]
        entry["posture"] = posture
        entries.append(entry)
    ctrl.data.qpos[:], ctrl.data.qvel[:] = saved_qpos, saved_qvel   # leave the simulation as it was
    mujoco.mj_forward(ctrl.model, ctrl.data)
    return entries


def write_solved(config_path, ctrl=None, model=None):
    """Store every waypoint's "solved" entry (see solved_entries) in a config file.

    Only the "solved" keys change; the raw waypoints are left as written. Pass a ctrl
    that was just reset() from this same file to reuse its solve; otherwise the file is
    re-solved on a fresh MjData. Returns True when the file changed (it is not rewritten
    when nothing changed)."""
    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController

    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not raw.get("waypoints"):
        return False
    if ctrl is None:
        if model is None:
            model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "assets/h1_2_shotput_scene.xml"))
        ctrl = WholeBodyShotPutController(model, mujoco.MjData(model))
        ctrl.reset(ThrowTrajectoryParams.from_config(path))
    entries = solved_entries(ctrl)
    if len(entries) != len(raw["waypoints"]):
        raise ValueError(f"{path}: {len(raw['waypoints'])} waypoints in the file, {len(entries)} resolved")
    for wp, entry in zip(raw["waypoints"], entries):
        wp["solved"] = entry
    text = json.dumps(raw, indent=2) + "\n"
    if text == path.read_text(encoding="utf-8"):
        return False
    path.write_text(text, encoding="utf-8")
    return True


def store_solved_for_run(ctrl, config_source):
    """Called by run_shotput (start and hot-reload) right after ctrl.reset(params): keep the
    config file's "solved" entries in step with the solve this run just did."""
    if config_source is None or Path(str(config_source)).suffix != ".json" or not Path(str(config_source)).is_file():
        return
    try:
        changed = write_solved(config_source, ctrl=ctrl)
    except Exception as error:   # never stop a simulation over this bookkeeping
        print(f"[solved] Could not store solved postures: {error}")
        return
    if changed:
        print(f"[solved] Stored every waypoint's solved posture (all joints) in {config_source}")


if __name__ == "__main__":
    import argparse

    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Stance solve report of a keyframe pose file, or store its solved postures.")
    parser.add_argument("config", nargs="?", default=str(root / "configs/waypoints/the_pilot.json"))
    parser.add_argument("--write-solved", action="store_true",
                        help="Store every waypoint's solved posture (all 51 joints) in the config's \"solved\" entries")
    args = parser.parse_args()
    if args.write_solved:
        changed = write_solved(args.config)
        print(f"{'Updated' if changed else 'Unchanged'}: solved postures in {args.config}")
        raise SystemExit(0)

    model = mujoco.MjModel.from_xml_path(str(root / "assets/h1_2_shotput_scene.xml"))
    data = mujoco.MjData(model)
    ctrl = WholeBodyShotPutController(model, data)
    ctrl.reset(ThrowTrajectoryParams.from_config(args.config))
    if ctrl.stance_solution is None:
        print("Config has balance_solve.on = false; solving with defaults for this report.")
        sol = solve_stance(ctrl.statics, data.qpos.copy())
    else:
        sol = ctrl.stance_solution
    print(format_report(sol, ctrl.joint_names))
    apply_stance(model, data, ctrl.kinematics, sol)
    print("  feet in pose-file terms (start_pose.planted_foot_xy_m = ankle point, heading):")
    for side, body in (("left", ctrl.kinematics.left_foot_body_id), ("right", ctrl.kinematics.right_foot_body_id)):
        rot = data.xmat[body].reshape(3, 3)
        print(f"    {side:5s} ankle = ({data.xpos[body][0]:+.4f}, {data.xpos[body][1]:+.4f}), "
              f"heading = {np.degrees(heading(rot)):+.1f} deg")
