"""
plan_export.py
--------------
Turn one moment (knot) of a solved throw into a keyframe pose file, e.g. a new start stance
taken from where the optimizer put the feet.

    python -m src.plan_export RUN_DIR --list                       # every knot: time, feet, loads
    python -m src.plan_export RUN_DIR --knot 10 --out configs/experiments/MY_POSE.json

The file is written in the pose-file schema (configs/README.md): the planted foot's ankle point
and heading as the plan has them, all 51 joint angles of that knot, holding_shot true before the
release knot and false from it on, and balance_solve on with the plan's own left-foot share at
that knot, so the pose is settled into a stance that can stand still (turn it off in the file for
an in-motion snapshot). It never overwrites a file unless --overwrite is given.
"""

import argparse
import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np

from .configuration import CONFIG_DIR
from .kinematics import H1Kinematics
from .throw_optimization import load_run, scene_path, sole_corners


class PlanMoments:
    """The knots of a solved run, as the pose-file schema sees them."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.plan = np.load(self.run_dir / "plan.npz")
        self.config, _ = load_run(self.run_dir)
        self.model = mujoco.MjModel.from_xml_path(scene_path(self.config))
        self.data = mujoco.MjData(self.model)
        self.kin = H1Kinematics(self.model, self.data)
        self.feet = {"left": self.kin.left_foot_body_id, "right": self.kin.right_foot_body_id}
        self.t = self.plan["t"]
        self.release_knot = int(self.plan["release_knot"])
        self.n_points = self.plan["forces"].shape[1] // 2
        bodies, local = sole_corners(self.model, mujoco.MjData(self.model), self.kin,
                                     self.config["feet"]["points"])
        self.sole_local = {"left": local[:self.n_points], "right": local[self.n_points:]}

    def at(self, k):
        """Knot k: time, each foot's ankle point, heading, tilt, sole height and planned load."""
        self.data.qpos[:] = self.plan["qpos"][k]
        mujoco.mj_kinematics(self.model, self.data)
        forces = self.plan["forces"][min(k, len(self.plan["forces"]) - 1)]
        out = {"knot": k, "t": float(self.t[k]), "pelvis_yaw_deg": math.degrees(math.atan2(
            self.data.xmat[self.kin.pelvis_id][3], self.data.xmat[self.kin.pelvis_id][0]))}
        for i, (side, body) in enumerate(self.feet.items()):
            rot = self.data.xmat[body].reshape(3, 3)
            soles = self.data.xpos[body] + self.sole_local[side] @ rot.T
            out[side] = {
                "ankle_xy": self.data.xpos[body][:2].copy(),
                "heading_deg": math.degrees(math.atan2(rot[1, 0], rot[0, 0])),
                "tilt_deg": math.degrees(math.acos(min(1.0, rot[2, 2]))),
                "lowest_mm": 1000 * float(soles[:, 2].min()), "highest_mm": 1000 * float(soles[:, 2].max()),
                "load_n": float(forces[i * self.n_points:(i + 1) * self.n_points, 2].sum()),
            }
        total = out["left"]["load_n"] + out["right"]["load_n"]
        out["left_share"] = out["left"]["load_n"] / total if total > 1e-9 else 0.5
        return out

    def table(self):
        lines = [f"{self.run_dir}: knots 0..{len(self.t) - 1}, release at knot {self.release_knot}",
                 "knot     t   pelvis |  left ankle xy   head  tilt  sole z (mm)   load |"
                 "  right ankle xy   head  tilt  sole z (mm)   load | left share"]
        for k in range(len(self.t)):
            m = self.at(k)
            row = f"{k:4d} {m['t']:5.3f} {m['pelvis_yaw_deg']:7.1f} |"
            for side in ("left", "right"):
                f = m[side]
                row += (f" ({f['ankle_xy'][0]:+.3f},{f['ankle_xy'][1]:+.3f}) {f['heading_deg']:6.1f} {f['tilt_deg']:5.1f}"
                        f" {f['lowest_mm']:5.0f}..{f['highest_mm']:<5.0f} {f['load_n']:6.0f} |")
            lines.append(row + f" {m['left_share']:5.2f}" + ("   <- release" if k == self.release_knot else ""))
        return "\n".join(lines)

    def pose_file(self, k, plant="right", balance=True, extends=None):
        """The keyframe config dict of knot k, planted on one foot (see the module docstring)."""
        m = self.at(k)
        foot = m[plant]
        names = [self.model.joint(int(j)).name for j in self.kin.act_joint_ids]
        qpos = self.plan["qpos"][k]
        posture = {name: round(float(qpos[self.model.jnt_qposadr[self.model.joint(name).id]]), 4) for name in names}
        config = {
            "extends": extends or "../keyframe_base.json",
            "description": (f"Knot {k} (t = {m['t']:.3f} s) of the solved throw in {self.run_dir}, planted on the "
                            f"{plant} foot; written by python -m src.plan_export."),
            "start_pose": {
                "planted_foot": plant,
                "planted_foot_xy_m": [round(float(v), 4) for v in foot["ankle_xy"]],
                "planted_foot_heading_deg": round(foot["heading_deg"], 2),
                "other_foot": "free",
                "holding_shot": bool(k < self.release_knot),
            },
            "balance_solve": {"on": bool(balance), "left_foot_weight": round(m["left_share"], 3)},
            "waypoints": [{"name": f"plan_knot_{k}", "hold_duration_s": 1.0, "posture": posture}],
        }
        return config, m


def main():
    parser = argparse.ArgumentParser(description="Write one knot of a solved throw as a keyframe pose file.")
    parser.add_argument("run_dir", help="a solved run (with plan.npz), e.g. docs/throw_optimization")
    parser.add_argument("--list", action="store_true", help="print every knot's time, foot spots and loads")
    parser.add_argument("--knot", type=int, help="the knot to export")
    parser.add_argument("--out", help="pose file to write, e.g. configs/experiments/MY_POSE.json")
    parser.add_argument("--plant", choices=("right", "left"), default="right", help="the foot the file plants")
    parser.add_argument("--no-balance", action="store_true", help="write balance_solve.on false (an in-motion snapshot)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing file")
    args = parser.parse_args()
    moments = PlanMoments(args.run_dir)
    if args.list or args.knot is None:
        print(moments.table())
        if args.knot is None:
            return
    if args.out is None:
        parser.error("--knot needs --out FILE")
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    extends = os.path.relpath(CONFIG_DIR / "keyframe_base.json", out.resolve().parent)
    config, m = moments.pose_file(args.knot, args.plant, not args.no_balance, extends)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, indent=2) + "\n")
    foot = m[args.plant]
    print(f"Wrote {out}: knot {args.knot} at t = {m['t']:.3f} s, {args.plant} foot planted at "
          f"({foot['ankle_xy'][0]:+.3f}, {foot['ankle_xy'][1]:+.3f}) heading {foot['heading_deg']:.1f} deg, "
          f"holding_shot {config['start_pose']['holding_shot']}, balance_solve "
          f"{'on' if config['balance_solve']['on'] else 'off'} at {config['balance_solve']['left_foot_weight']:.2f} left")
    if foot["tilt_deg"] > 1.0 or foot["lowest_mm"] > 3.0:
        print(f"  note: in the plan this foot is not flat on the floor (tilt {foot['tilt_deg']:.1f} deg, sole "
              f"{foot['lowest_mm']:.0f}..{foot['highest_mm']:.0f} mm); the file puts it flat, so the body turns with it")


if __name__ == "__main__":
    main()
