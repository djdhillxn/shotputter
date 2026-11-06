"""Prototype (scratch only): contact-consistent stance solve + static-feedforward hold test.

1. Start from the standing-technique waypoint[0] human prior.
2. Solve for floating-base pose + 12 leg joints so BOTH soles are flat on z=0,
   foot yaw/placement stay near the prior, and the CoM projects to a chosen
   point inside the support polygon (support_ratio). Upper body is kept at the prior.
3. Compute contact-consistent static torques tau* (S^T tau + Jc^T f = g(q)).
4. Simulate tau = tau* + Kp (q* - q) + Kd (0 - qd) with only a light CoM correction, for 60 s.
"""
import sys
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

ROOT = Path("/Users/dhillo/Garage/fall26/hwlatexspace/580/shotputter")
sys.path.insert(0, str(ROOT))
from src.controller import ThrowTrajectoryParams, WholeBodyShotPutController
from src.configuration import apply_cli_overrides

np.set_printoptions(precision=3, suppress=True)
model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/h1_2_shotput_scene.xml"))
MODE = sys.argv[1] if len(sys.argv) > 1 else "default"
if MODE in ("elliptic", "both"):
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10.0
if MODE in ("noslip", "both"):
    model.opt.noslip_iterations = 10
print("contact mode:", MODE, "cone", model.opt.cone, "impratio", model.opt.impratio, "noslip", model.opt.noslip_iterations)
data = mujoco.MjData(model)
ctrl = WholeBodyShotPutController(model, data)
kin = ctrl.kinematics
names = ctrl.joint_names
SHOT_M = float(model.body_mass[kin.shot_body_id])

params = ThrowTrajectoryParams.from_config(ROOT / "configs/experiments/the_standing_technique.json")
apply_cli_overrides(params, {"hold": True})
ctrl.reset(params)
q_prior = ctrl.q_cocked.copy()
base_prior = data.qpos[:7].copy()

FEET = {"L": (kin.left_foot_geom_id, kin.left_foot_body_id), "R": (kin.right_foot_geom_id, kin.right_foot_body_id)}


def sole_local(geom_id, body_id):
    """Sole vertices expressed in the foot BODY frame (flat foot => these lie on a plane)."""
    mid = int(model.geom_dataid[geom_id])
    a, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    v = model.mesh_vert[a:a + n]
    # geom frame -> body frame
    Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, model.geom_quat[geom_id]); Rg = Rg.reshape(3, 3)
    vb = v @ Rg.T + model.geom_pos[geom_id]
    zmin = vb[:, 2].min()
    sole = vb[vb[:, 2] < zmin + 0.002]
    hull = ConvexHull(sole[:, :2])
    return sole[hull.vertices], zmin


SOLE = {k: sole_local(*FEET[k]) for k in FEET}
for k, (poly, zmin) in SOLE.items():
    print(f"{k} sole in foot frame: x in [{poly[:,0].min():.3f},{poly[:,0].max():.3f}] y in "
          f"[{poly[:,1].min():.3f},{poly[:,1].max():.3f}], sole depth below ankle-roll origin {zmin:.3f} m")

LEG = list(range(12))
UPPER_FIXED = q_prior.copy()
lo = model.jnt_range[kin.act_joint_ids[LEG], 0]
hi = model.jnt_range[kin.act_joint_ids[LEG], 1]


def set_state(x):
    data.qpos[:3] = x[:3]
    quat = np.zeros(4); mujoco.mju_axisAngle2Quat(quat, np.array([0, 0, 1.0]), 0.0)
    # base orientation from rotation vector x[3:6]
    rv = x[3:6]; ang = np.linalg.norm(rv)
    if ang < 1e-12:
        quat = np.array([1.0, 0, 0, 0])
    else:
        mujoco.mju_axisAngle2Quat(quat, rv / ang, ang)
    data.qpos[3:7] = quat
    q = UPPER_FIXED.copy(); q[LEG] = x[6:]
    kin.set_actuated_q(q)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    # put shot at hand for CoM
    qa = kin.shot_qpos_adr
    data.qpos[qa:qa + 3] = data.site_xpos[kin.right_hand_site_id]
    return q


def com_with_shot():
    # subtree_com needs mj_comPos (done); add shot at hand site
    rc = data.subtree_com[kin.pelvis_id]
    hand = data.site_xpos[kin.right_hand_site_id]
    return (kin.robot_mass_kg * rc + SHOT_M * hand) / (kin.robot_mass_kg + SHOT_M)


def foot_center_world(k):
    poly, zmin = SOLE[k]
    _, b = FEET[k]
    c = np.array([poly[:, 0].mean(), poly[:, 1].mean(), zmin])
    return data.xpos[b] + data.xmat[b].reshape(3, 3) @ c


# Targets from the prior: keep foot yaws and xy roughly where the human prior put them
set_state(np.concatenate([base_prior[:3], np.zeros(3), q_prior[LEG]]))
# base_prior quaternion is pure yaw -pi/2
yaw0 = -np.pi / 2
x0 = np.concatenate([base_prior[:3], [0, 0, yaw0], q_prior[LEG]])
set_state(x0)
foot_xy_prior = {k: foot_center_world(k)[:2].copy() for k in FEET}
foot_yaw_prior = {}
for k in FEET:
    R = data.xmat[FEET[k][1]].reshape(3, 3)
    foot_yaw_prior[k] = np.arctan2(R[1, 0], R[0, 0])


def residuals(x, support_ratio, stance_scale):
    q = set_state(x)
    r = []
    for k in FEET:
        _, b = FEET[k]
        R = data.xmat[b].reshape(3, 3)
        r += [30 * R[2, 0], 30 * R[2, 1]]                       # sole flat (foot z || world z)
        r += [100 * foot_center_world(k)[2]]                     # sole on floor
        yaw = np.arctan2(R[1, 0], R[0, 0])
        r += [3 * np.arctan2(np.sin(yaw - foot_yaw_prior[k]), np.cos(yaw - foot_yaw_prior[k]))]
    # stance: keep the inter-foot vector near the prior (scaled)
    mid_prior = 0.5 * (foot_xy_prior["L"] + foot_xy_prior["R"])
    for k in FEET:
        tgt = mid_prior + stance_scale * (foot_xy_prior[k] - mid_prior)
        r += list(5 * (foot_center_world(k)[:2] - tgt))
    # CoM over a point between the feet: support_ratio = fraction toward LEFT foot (same as config)
    c = com_with_shot()
    pl, pr = foot_center_world("L")[:2], foot_center_world("R")[:2]
    tgt = (1 - support_ratio) * pr + support_ratio * pl
    r += list(50 * (c[:2] - tgt))
    # stay close to the human prior
    r += list(0.5 * (q[LEG] - q_prior[LEG]))
    r += [0.5 * x[3], 0.5 * x[4]]                                # pelvis roughly level
    return np.array(r)


def solve(support_ratio, stance_scale=1.0):
    margin = 0.06  # keep every leg joint >= ~3.4 deg away from its limit
    lb = np.concatenate([[-np.inf] * 3, [-0.6, -0.6, -np.inf], lo + margin])
    ub = np.concatenate([[np.inf] * 3, [0.6, 0.6, np.inf], hi - margin])
    sol = least_squares(residuals, np.clip(x0, lb, ub), bounds=(lb, ub), args=(support_ratio, stance_scale),
                        xtol=1e-10, ftol=1e-10, max_nfev=2000)
    return sol.x


def contact_static_torques(q_full_set=True):
    mujoco.mj_forward(model, data)
    nv = model.nv
    J = []
    for k in FEET:
        jp = np.zeros((3, nv)); jr = np.zeros((3, nv))
        mujoco.mj_jacBody(model, data, jp, jr, FEET[k][1]); J += [jp, jr]
    Jc = np.vstack(J)
    # gravity of the robot only (exclude the free shot dofs) + shot weight at the hand
    g = data.qfrc_bias.copy()
    jph = np.zeros((3, nv)); mujoco.mj_jacSite(model, data, jph, None, kin.right_hand_site_id)
    g += -jph.T @ np.array([0, 0, -SHOT_M * 9.81])
    base = np.arange(6); act = kin.act_dof_adr
    # Re-express each foot wrench about its sole centre so 'moment' == CoP offset * Fz.
    T = np.zeros((12, 12))
    for i, k in enumerate(FEET):
        r = foot_center_world(k) - data.xpos[FEET[k][1]]
        S = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        blk = np.eye(6); blk[3:, :3] = S   # moment about body origin = m_c + r x F
        T[6*i:6*i+6, 6*i:6*i+6] = blk
    A_b, A_a = (Jc[:, base].T) @ T, (Jc[:, act].T) @ T
    # cost: moments about sole centres (=> centred CoP) + tiny torque regulariser
    Wm = np.diag([0, 0, 0, 1, 1, 0.1] * 2)
    H = Wm + 1e-4 * A_a.T @ A_a + 1e-8 * np.eye(12)
    K = np.block([[H, A_b.T], [A_b, np.zeros((6, 6))]])
    w = np.linalg.solve(K, np.concatenate([1e-4 * A_a.T @ g[act], g[base]]))[:12]
    return g[act] - A_a @ w, w


verbose_cop = True
def hold_test(x, T=600.0, com_fb=True, label=""):
    mujoco.mj_resetData(model, data)
    q_star = set_state(x)
    # drop to exact contact: lowest sole point to z=0
    mujoco.mj_forward(model, data)
    zmin = min(foot_center_world(k)[2] for k in FEET)
    data.qpos[2] -= zmin
    mujoco.mj_forward(model, data)
    qa = kin.shot_qpos_adr
    data.qpos[qa:qa + 3] = data.site_xpos[kin.right_hand_site_id]
    data.qpos[qa + 3:qa + 7] = data.xquat[kin.right_wrist_body_id]
    data.eq_active[0] = 1
    if model.neq > 1:
        data.eq_active[1] = 0
    mujoco.mj_forward(model, data)
    tau_star, f = contact_static_torques()
    c0 = com_with_shot().copy()
    feet0 = {k: data.xpos[FEET[k][1]].copy() for k in FEET}
    print(f"\n--- hold test {label}: static wrench split Fz L/R = {f[2]:.0f}/{f[8]:.0f} N; "
          f"tau* ankles L(p,r)=({tau_star[4]:+.1f},{tau_star[5]:+.1f}) R(p,r)=({tau_star[10]:+.1f},{tau_star[11]:+.1f}) Nm")
    n = int(T / model.opt.timestep)
    worst = 0.0
    for k in range(n):
        q, dq = kin.get_actuated_q_dq()
        tau = tau_star + ctrl.kp * (q_star - q) - ctrl.kd * dq
        if com_fb:
            # light whole-body CoM feedback through the ankles, in the WORLD frame mapped to each foot frame
            mujoco.mj_comPos(model, data)
            c = com_with_shot()
            e = c[:2] - c0[:2]
            for side, (ip, ir) in (("L", (4, 5)), ("R", (10, 11))):
                R = data.xmat[FEET[side][1]].reshape(3, 3)
                e_f = R[:2, :2].T @ e            # error in foot frame (x fwd, y left)
                tau[ip] += 300 * e_f[0]
                tau[ir] += -300 * e_f[1]
        data.ctrl[:] = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)
        worst = max(worst, float(np.abs(np.degrees(q[:13] - q_star[:13])).max()))
        if data.qpos[2] < 0.6 or (k % 50000 == 0 and k > 0 and verbose_cop):
            mujoco.mj_comPos(model, data)
            cops = []
            for side in FEET:
                gid, bid = FEET[side]
                fz = 0.0; m = np.zeros(2)
                for ci in range(data.ncon):
                    con = data.contact[ci]
                    if gid in (con.geom1, con.geom2):
                        cf = np.zeros(6); mujoco.mj_contactForce(model, data, ci, cf)
                        fw = con.frame.reshape(3, 3).T @ cf[:3]
                        fz += abs(fw[2]); m += abs(fw[2]) * con.pos[:2]
                if fz > 1:
                    cop = m / fz
                    R = data.xmat[bid].reshape(3, 3)
                    loc = R[:2, :2].T @ (cop - data.xpos[bid][:2])
                    cops.append(f"{side}: Fz={fz:4.0f} CoP(foot frame)=({100*loc[0]:+.1f},{100*loc[1]:+.1f}) cm")
                else:
                    cops.append(f"{side}: airborne")
            slip = " ".join(f"{k}slip={1000*np.linalg.norm(data.xpos[FEET[k][1]][:2]-feet0[k][:2]):.1f}mm" for k in FEET)
            print(f"   t={data.time:5.2f} z={data.qpos[2]:.3f} {slip} | " + " | ".join(cops))
        if data.qpos[2] < 0.6:
            break
        if k % int(10 / model.opt.timestep) == 0:
            mujoco.mj_comPos(model, data)
            print(f"   t={data.time:5.1f}s pelvis z={data.qpos[2]:.3f} CoM drift={100*np.linalg.norm(com_with_shot()[:2]-c0[:2]):.2f} cm "
                  f"max leg/torso tracking err so far={worst:.2f} deg")
    print(f"   RESULT: t={data.time:.1f}s pelvis z={data.qpos[2]:.3f} -> {'FELL' if data.qpos[2] < 0.72 else 'HELD'}")
    return q_star


for sr in (0.35, 0.5):
    x = solve(sr)
    q_star = set_state(x)
    print(f"\n=== Solved stance for support_ratio={sr} (fraction of CoM toward LEFT/front foot) ===")
    res = residuals(x, sr, 1.0)
    for k in FEET:
        R = data.xmat[FEET[k][1]].reshape(3, 3)
        print(f"  {k} foot tilt={np.degrees(np.arccos(np.clip(R[2,2],-1,1))):.2f} deg, sole z={1000*foot_center_world(k)[2]:+.1f} mm, "
              f"yaw={np.degrees(np.arctan2(R[1,0],R[0,0])):+.1f} deg")
    print("  joint changes vs human prior (deg):")
    for i in LEG:
        d = np.degrees(q_star[i] - q_prior[i])
        print(f"    {names[i]:26s} prior {q_prior[i]:+.3f} -> {q_star[i]:+.3f}  ({d:+.1f})")
    print(f"  pelvis roll/pitch = {np.degrees(x[3]):+.1f}/{np.degrees(x[4]):+.1f} deg")
    hold_test(x, T=600.0, com_fb=True, label=f"sr={sr}, tau* + PD + light CoM fb")


# Contrast: the existing human prior but with correct contact feedforward only (no stance solve)

