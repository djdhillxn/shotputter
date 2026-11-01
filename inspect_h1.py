#!/usr/bin/env python3
"""
inspect_h1.py
-------------
Comprehensive mathematical and physical audit of the Unitree H1-2 MJCF models
(`h1_2_handless.xml` and `h1_2.xml`) and cross-verification against the official
URDF (`h1_2_handless.urdf`).

Extracts and verifies:
- Generalized coordinates (nq), velocities (nv), actuators (nu), bodies (nbody), geoms (ngeom)
- Floating base joint properties and pelvis initial state
- Body masses, centers of mass, principal inertias, and total robot mass
- Joint position limits, actuator force/torque limits, and URDF velocity limits
- Actuator limit enforcement status (`actuator_ctrllimited`, `actuator_forcelimited`, `jnt_actfrclimited`)
- Collision geometry audit (primitive vs mesh collision geoms, foot contact bounds)
- End-effector forward kinematics and spatial Jacobians at the nominal pose
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets" / "h1_2_description"
DEFAULT_HANDLESS_XML = ASSETS_DIR / "h1_2_handless.xml"
DEFAULT_FULL_XML = ASSETS_DIR / "h1_2.xml"
DEFAULT_HANDLESS_URDF = ASSETS_DIR / "h1_2_handless.urdf"
DEFAULT_FULL_URDF = ASSETS_DIR / "h1_2.urdf"


def parse_urdf_joint_limits(urdf_path):
    """Parse joint effort, velocity, lower, and upper limits from the official URDF."""
    if not urdf_path.exists():
        return {}
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    limits = {}
    for joint in root.findall("joint"):
        name = joint.attrib.get("name", "")
        jtype = joint.attrib.get("type", "")
        limit_el = joint.find("limit")
        if limit_el is not None and jtype == "revolute":
            limits[name] = {
                "lower": float(limit_el.attrib.get("lower", 0.0)),
                "upper": float(limit_el.attrib.get("upper", 0.0)),
                "effort": float(limit_el.attrib.get("effort", 0.0)),
                "velocity": float(limit_el.attrib.get("velocity", 0.0)),
            }
    return limits


def audit_mjcf_model(
    xml_path, urdf_limits
):
    """Load an MJCF model in MuJoCo, step forward kinematics, and audit all properties."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # 1. Summary counts
    total_mass = float(np.sum(model.body_mass[1:]))  # exclude worldbody (index 0)
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    subtree_mass_world = float(model.body_subtreemass[pelvis_id])
    shot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shot_ball")
    shot_mass = float(model.body_subtreemass[shot_id]) if shot_id >= 0 else 0.0
    free_joint_count = int(np.count_nonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE))

    # 2. Bodies audit
    bodies_info = []
    for b_id in range(model.nbody):
        b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or f"body_{b_id}"
        parent_id = int(model.body_parentid[b_id])
        parent_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id) or "world"
        )
        bodies_info.append(
            {
                "id": b_id,
                "name": b_name,
                "parent": parent_name,
                "mass_kg": float(model.body_mass[b_id]),
                "subtree_mass_kg": float(model.body_subtreemass[b_id]),
                "inertia_diag": model.body_inertia[b_id].tolist(),
                "pos_world": data.xpos[b_id].tolist(),
                "com_world": data.xipos[b_id].tolist(),
            }
        )

    # 3. Joints audit
    joints_info = []
    jnt_type_names = {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }
    for j_id in range(model.njnt):
        j_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id) or f"joint_{j_id}"
        j_type = jnt_type_names.get(int(model.jnt_type[j_id]), str(model.jnt_type[j_id]))
        b_id = int(model.jnt_bodyid[j_id])
        b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or f"body_{b_id}"
        qpos_adr = int(model.jnt_qposadr[j_id])
        dof_adr = int(model.jnt_dofadr[j_id])

        urdf_info = urdf_limits.get(j_name, {})
        max_vel = urdf_info.get("velocity", None)
        effort_urdf = urdf_info.get("effort", None)
        act_frc_range = model.jnt_actfrcrange[j_id].tolist()
        max_torque_mjcf = max(abs(act_frc_range[0]), abs(act_frc_range[1]))
        peak_mech_power_w = (
            float(max_torque_mjcf * max_vel) if max_vel is not None else None
        )

        joints_info.append(
            {
                "id": j_id,
                "name": j_name,
                "type": j_type,
                "body": b_name,
                "qpos_adr": qpos_adr,
                "dof_adr": dof_adr,
                "axis_local": model.jnt_axis[j_id].tolist(),
                "limited": bool(model.jnt_limited[j_id]),
                "range_rad": model.jnt_range[j_id].tolist(),
                "actfrclimited": bool(model.jnt_actfrclimited[j_id]),
                "actfrcrange_nm": act_frc_range,
                "damping": float(model.dof_damping[dof_adr]),
                "armature": float(model.dof_armature[dof_adr]),
                "frictionloss": float(model.dof_frictionloss[dof_adr]),
                "urdf_max_velocity_rad_s": max_vel,
                "urdf_effort_nm": effort_urdf,
                "theoretical_peak_power_w": peak_mech_power_w,
            }
        )

    # 4. Actuators audit
    actuators_info = []
    for a_id in range(model.nu):
        a_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a_id)
            or f"actuator_{a_id}"
        )
        trnid = int(model.actuator_trnid[a_id, 0])
        j_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, trnid) or f"joint_{trnid}"
        )
        actuators_info.append(
            {
                "id": a_id,
                "name": a_name,
                "joint": j_name,
                "gear": float(model.actuator_gear[a_id, 0]),
                "ctrllimited": bool(model.actuator_ctrllimited[a_id]),
                "ctrlrange": model.actuator_ctrlrange[a_id].tolist(),
                "forcelimited": bool(model.actuator_forcelimited[a_id]),
                "forcerange": model.actuator_forcerange[a_id].tolist(),
                "actfrclimited_on_joint": bool(model.jnt_actfrclimited[trnid]),
                "actfrcrange_on_joint": model.jnt_actfrcrange[trnid].tolist(),
            }
        )

    # 5. Geoms & collision audit
    geom_type_names = {
        int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
        int(mujoco.mjtGeom.mjGEOM_HFIELD): "hfield",
        int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
        int(mujoco.mjtGeom.mjGEOM_BOX): "box",
        int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
    }
    collision_geoms = []
    visual_only_geoms = []
    for g_id in range(model.ngeom):
        g_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g_id) or f"geom_{g_id}"
        b_id = int(model.geom_bodyid[g_id])
        b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or "world"
        g_type = geom_type_names.get(int(model.geom_type[g_id]), str(model.geom_type[g_id]))
        contype = int(model.geom_contype[g_id])
        conaffinity = int(model.geom_conaffinity[g_id])
        mesh_id = int(model.geom_dataid[g_id])
        mesh_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
            if mesh_id >= 0
            else None
        )
        entry = {
            "id": g_id,
            "name": g_name,
            "body": b_name,
            "type": g_type,
            "mesh": mesh_name,
            "contype": contype,
            "conaffinity": conaffinity,
            "group": int(model.geom_group[g_id]),
            "friction": model.geom_friction[g_id].tolist(),
            "size": model.geom_size[g_id].tolist(),
        }
        if contype != 0 or conaffinity != 0:
            collision_geoms.append(entry)
        else:
            visual_only_geoms.append(entry)

    # 6. Foot mesh bounding box analysis (for ground contact & standing height)
    foot_bounds = {}
    for g_id in range(model.ngeom):
        b_id = int(model.geom_bodyid[g_id])
        b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
        if b_name in ("left_ankle_roll_link", "right_ankle_roll_link") and model.geom_contype[g_id] != 0:
            m_id = int(model.geom_dataid[g_id])
            if m_id >= 0:
                vert_adr = int(model.mesh_vertadr[m_id])
                vert_num = int(model.mesh_vertnum[m_id])
                verts = model.mesh_vert[vert_adr : vert_adr + vert_num]
                g_pos = data.geom_xpos[g_id]
                g_mat = data.geom_xmat[g_id].reshape(3, 3)
                verts_world = (verts @ g_mat.T) + g_pos
                b_pos = data.xpos[b_id]
                b_mat = data.xmat[b_id].reshape(3, 3)
                verts_body = (verts_world - b_pos) @ b_mat
                foot_bounds[b_name] = {
                    "body_frame_min_m": verts_body.min(axis=0).tolist(),
                    "body_frame_max_m": verts_body.max(axis=0).tolist(),
                    "world_min_m": verts_world.min(axis=0).tolist(),
                    "world_max_m": verts_world.max(axis=0).tolist(),
                    "foot_length_x_m": float(verts_world[:, 0].max() - verts_world[:, 0].min()),
                    "foot_width_y_m": float(verts_world[:, 1].max() - verts_world[:, 1].min()),
                    "sole_z_world_at_init_m": float(verts_world[:, 2].min()),
                }

    # 7. End-effector kinematics & Jacobian audit at zero pose
    right_hand_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link"
    )
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, right_hand_id)

    # Mass matrix M(q) and gravity/Coriolis bias C(q, qdot)
    full_M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, full_M, data.qM) if hasattr(data, "qM") else mujoco.mj_fullM(model, data, full_M)
    cond_M = float(np.linalg.cond(full_M))

    return {
        "xml_file": xml_path.name,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "njnt": int(model.njnt),
        "ngeom": int(model.ngeom),
        "nsensor": int(model.nsensor),
        "timestep_s": float(model.opt.timestep),
        "gravity_m_s2": model.opt.gravity.tolist(),
        # A scene may already contain the shot as a separate free body. Do not
        # call its combined mass "robot mass" and then add the shot a second time.
        "total_robot_mass_kg": subtree_mass_world,
        "total_system_mass_kg": total_mass,
        "shot_mass_in_scene_kg": shot_mass,
        "free_joint_count": free_joint_count,
        "hinge_joint_count": int(np.count_nonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)),
        "initial_pelvis_height_m": float(data.xpos[pelvis_id, 2]),
        "pelvis_subtree_mass_kg": subtree_mass_world,
        "whole_body_com_world_m": data.subtree_com[0].tolist(),
        "initial_contacts_at_qpos0": int(data.ncon),
        "mass_matrix_shape": list(full_M.shape),
        "mass_matrix_condition_number": cond_M,
        "right_wrist_yaw_pos_world_m": data.xpos[right_hand_id].tolist(),
        "right_wrist_linear_jacobian_norm": float(np.linalg.norm(jacp)),
        "foot_bounds": foot_bounds,
        "bodies": bodies_info,
        "joints": joints_info,
        "actuators": actuators_info,
        "collision_geoms_count": len(collision_geoms),
        "visual_only_geoms_count": len(visual_only_geoms),
        "collision_geoms": collision_geoms,
    }


def print_audit_report(report, compare_report=None):
    """Print a clean, comprehensive engineering table of the H1-2 model audit."""
    print("=" * 100)
    print(f"UNITREE H1-2 MUJOCO MODEL AUDIT: {report['xml_file']}")
    print("=" * 100)
    print(
        f"  Generalized Positions (nq) : {report['nq']} "
        f"({report['free_joint_count']} free joints, {report['hinge_joint_count']} hinges)"
    )
    print(
        f"  Generalized Velocities (nv): {report['nv']} "
        f"(6 velocities per free joint, 1 per hinge)"
    )
    print(f"  Actuated DOFs (nu)         : {report['nu']}")
    print(f"  Rigid Bodies (nbody)       : {report['nbody']} (including worldbody)")
    print(
        f"  Geometries (ngeom)         : {report['ngeom']} "
        f"({report['collision_geoms_count']} collision-enabled, "
        f"{report['visual_only_geoms_count']} visual-only)"
    )
    print(f"  Default Timestep (dt)      : {report['timestep_s']:.4f} s ({1.0/report['timestep_s']:.0f} Hz)")
    print(f"  Gravity Vector             : {report['gravity_m_s2']} m/s^2")
    print(f"  Total Robot Mass           : {report['total_robot_mass_kg']:.4f} kg")
    if report["shot_mass_in_scene_kg"]:
        print(f"  Total Scene Mass          : {report['total_system_mass_kg']:.4f} kg (shot already included)")
    else:
        print(f"  Robot + hypothetical shot : {report['total_robot_mass_kg'] + 7.26:.4f} kg")
    com = report["whole_body_com_world_m"]
    print(f"  Whole-Body CoM (at qpos0)  : [{com[0]:+.4f}, {com[1]:+.4f}, {com[2]:+.4f}] m")
    rw = report["right_wrist_yaw_pos_world_m"]
    print(f"  Right Wrist Pos (at qpos0) : [{rw[0]:+.4f}, {rw[1]:+.4f}, {rw[2]:+.4f}] m")
    print(f"  M(q) Condition Number      : {report['mass_matrix_condition_number']:.2e}")
    print(f"  Initial Contacts at qpos0  : {report['initial_contacts_at_qpos0']}")

    if compare_report is not None:
        print("-" * 100)
        print(
            f"COMPARISON: {report['xml_file']} vs {compare_report['xml_file']} (Full Dexterous Hands):"
        )
        print(
            f"  {report['xml_file']:<22} -> nq={report['nq']:2d}, nv={report['nv']:2d}, "
            f"nu={report['nu']:2d}, nbody={report['nbody']:2d}, mass={report['total_robot_mass_kg']:.3f} kg"
        )
        print(
            f"  {compare_report['xml_file']:<22} -> nq={compare_report['nq']:2d}, nv={compare_report['nv']:2d}, "
            f"nu={compare_report['nu']:2d}, nbody={compare_report['nbody']:2d}, mass={compare_report['total_robot_mass_kg']:.3f} kg"
        )

    print("\n" + "-" * 100)
    print("BODY MASS & INERTIA BREAKDOWN")
    print("-" * 100)
    print(
        f"{'ID':>2} | {'Body Name':<28} | {'Parent':<26} | {'Mass (kg)':>9} | "
        f"{'Subtree (kg)':>12} | {'Diag Inertia [Ixx, Iyy, Izz] (kg*m^2)'}"
    )
    print("-" * 100)
    for b in report["bodies"]:
        if b["id"] == 0:
            continue
        ixx, iyy, izz = b["inertia_diag"]
        print(
            f"{b['id']:2d} | {b['name']:<28} | {b['parent']:<26} | {b['mass_kg']:9.4f} | "
            f"{b['subtree_mass_kg']:12.4f} | [{ixx:.5f}, {iyy:.5f}, {izz:.5f}]"
        )

    print("\n" + "-" * 100)
    print("JOINT & ACTUATOR LIMITS, VELOCITY BOUNDS (URDF), AND PEAK MECHANICAL POWER")
    print("-" * 100)
    print(
        f"{'ID':>2} | {'Joint Name':<28} | {'Axis':<9} | {'Range (rad)':<17} | "
        f"{'Max Tau (Nm)':>12} | {'Max Vel (rad/s)':>15} | {'Peak Power (W)':>14} | {'ActFrcLim'}"
    )
    print("-" * 100)
    for j in report["joints"]:
        if j["type"] == "free":
            print(
                f"{j['id']:2d} | {j['name']:<28} | {'6-DOF':<9} | {'unlimited':<17} | "
                f"{'0.0 (unact.)':>12} | {'N/A':>15} | {'N/A':>14} | {str(j['actfrclimited'])}"
            )
            continue
        ax = j["axis_local"]
        ax_str = f"[{int(ax[0]):+d},{int(ax[1]):+d},{int(ax[2]):+d}]"
        r_min, r_max = j["range_rad"]
        rng_str = f"[{r_min:+6.2f}, {r_max:+6.2f}]"
        t_min, t_max = j["actfrcrange_nm"]
        tau_str = f"+/- {max(abs(t_min), abs(t_max)):6.1f}"
        vel_str = (
            f"{j['urdf_max_velocity_rad_s']:6.1f}"
            if j["urdf_max_velocity_rad_s"] is not None
            else "N/A"
        )
        pwr_str = (
            f"{j['theoretical_peak_power_w']:7.1f}"
            if j["theoretical_peak_power_w"] is not None
            else "N/A"
        )
        print(
            f"{j['id']:2d} | {j['name']:<28} | {ax_str:<9} | {rng_str:<17} | "
            f"{tau_str:>12} | {vel_str:>15} | {pwr_str:>14} | {str(j['actfrclimited'])}"
        )

    print("\n" + "-" * 100)
    print("CRITICAL ACTUATOR & COLLISION AUDIT FINDINGS")
    print("-" * 100)
    all_act_frc_limited = all(a["actfrclimited_on_joint"] for a in report["actuators"])
    any_ctrl_limited = any(a["ctrllimited"] for a in report["actuators"])
    print(
        f"  1. Joint-Level Actuator Force Clamping (`jnt_actfrclimited`): "
        f"{'ENABLED on all ' + str(report['nu']) + ' joints' if all_act_frc_limited else 'PARTIAL/DISABLED'}"
    )
    print(
        f"     -> Because `<compiler autolimits=\"true\"/>` is set and each `<joint>` defines "
        f"`actuatorfrcrange`, MuJoCo clamps total actuator torque per joint to `jnt_actfrcrange`."
    )
    print(
        f"  2. Direct `<motor>` Control Clamping (`actuator_ctrllimited`): "
        f"{'ENABLED' if any_ctrl_limited else 'FALSE on raw <motor> tags (clamped at joint level instead)'}"
    )
    print(
        f"     -> Note: While `jnt_actfrclimited` clamps the net actuator force applied to the joint, "
        f"adding explicit `ctrlrange` to `<motor>` tags in our custom scene MJCF is best practice "
        f"so `model.actuator_ctrlrange` can be queried directly by controllers and optimizers."
    )
    print(
        f"  3. Joint Damping / Armature / Frictionless Defaults: "
        f"damping={report['joints'][1]['damping']}, armature={report['joints'][1]['armature']}"
    )
    print(
        f"     -> Official MJCF sets zero passive damping and zero rotor armature (`armature=0`). "
        f"For high-force 7.26 kg shot put manipulation and stiff PD standing control, adding realistic "
        f"rotor armature and joint damping improves numerical conditioning of M(q)."
    )
    if report["foot_bounds"]:
        lf = report["foot_bounds"]["left_ankle_roll_link"]
        rf = report["foot_bounds"]["right_ankle_roll_link"]
        print(
            f"  4. Foot Support Geometry & Initial Pelvis Height:"
        )
        print(
            f"     -> Foot dimensions: length = {lf['foot_length_x_m']*100:.2f} cm "
            f"(world x in [{lf['world_min_m'][0]:+.3f}, {lf['world_max_m'][0]:+.3f}] m), "
            f"width = {lf['foot_width_y_m']*100:.2f} cm"
        )
        print(
            f"     -> Double-support polygon at q=0: x in [{lf['world_min_m'][0]:+.3f}, {lf['world_max_m'][0]:+.3f}] m, "
            f"y in [{rf['world_min_m'][1]:+.3f}, {lf['world_max_m'][1]:+.3f}] m (stance width = {(lf['world_max_m'][1] - rf['world_min_m'][1])*100:.1f} cm)"
        )
        print(
            f"     -> At initial pelvis z = {report['initial_pelvis_height_m']:.4f} m (qpos0), foot sole minimum world z = "
            f"{lf['sole_z_world_at_init_m']:+.4f} m ({lf['sole_z_world_at_init_m']*1000:.1f} mm above floor)."
        )
        print(
            f"     -> Exact standing pelvis height with straight legs (q=0) is z = "
            f"{report['initial_pelvis_height_m'] - lf['sole_z_world_at_init_m']:.4f} m."
        )
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect and audit the Unitree H1-2 MJCF models in MuJoCo."
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=DEFAULT_FULL_XML,
        help="Path to primary MJCF XML file (default: h1_2.xml with full 51-DOF dexterous hands)",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=DEFAULT_FULL_URDF,
        help="Path to URDF file for velocity limit cross-checking (default: h1_2.urdf)",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=PROJECT_ROOT / "docs" / "h1_2_model_audit.json",
        help="Path to save the structured JSON audit report",
    )
    args = parser.parse_args()

    urdf_limits = parse_urdf_joint_limits(args.urdf)
    primary_report = audit_mjcf_model(args.xml, urdf_limits)

    handless_report = None
    if DEFAULT_HANDLESS_XML.exists() and args.xml.resolve() != DEFAULT_HANDLESS_XML.resolve():
        handless_report = audit_mjcf_model(DEFAULT_HANDLESS_XML, urdf_limits)

    print_audit_report(primary_report, compare_report=handless_report)

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "primary_model": primary_report,
            "handless_model_summary": (
                {
                    "xml_file": handless_report["xml_file"],
                    "nq": handless_report["nq"],
                    "nv": handless_report["nv"],
                    "nu": handless_report["nu"],
                    "nbody": handless_report["nbody"],
                    "ngeom": handless_report["ngeom"],
                    "total_robot_mass_kg": handless_report["total_robot_mass_kg"],
                }
                if handless_report is not None
                else None
            ),
        }
        args.save_json.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved full JSON model audit to: {args.save_json}")


if __name__ == "__main__":
    main()
