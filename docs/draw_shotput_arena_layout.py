"""Draw the top view of the shot-put arena in world coordinates, with the keyframe stances.

One figure: the circle, stop board and landing sector (World Athletics dimensions), the world
frame and heading convention, both feet of each keyframe file as the controller places them
(each keyframe's start_pose, then its balance solve), and, when docs/latest_put holds a
played-back run, where that put landed.

From shotputter/: python docs/draw_shotput_arena_layout.py
"""

import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Wedge
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.controller import ThrowTrajectoryParams, WholeBodyShotPutController   # noqa: E402
from src.shot import SECTOR_ANGLE_DEG                                             # noqa: E402
from src.utils import heading                                                      # noqa: E402

INK, GRAY, GRID = "#203149", "#8e9bae", "#e3e8ef"
CIRCLE_EDGE, CIRCLE_FILL, SECTOR_EDGE, SECTOR_FILL = "#2874ba", "#f2f6fb", "#d77923", "#fdf6ea"
BOARD, BOARD_EDGE, SHOT = "#d9534f", "#990000", "#d4a017"
RADIUS_M = 1.0675            # inside radius of the circle (diameter 2.135 m)
BOARD_CHORD_M = 1.21         # stop board: chord of its inner edge, on the circle's (World Athletics)
BOARD_WIDTH_M = 0.112        # top width of the board, outward from the rim
KEYFRAMES = (                # file, label, colour
    ("the_pilot", "start stance", "#2874ba"),
    ("the_one_after_the_initial_stance", "turned (power position)", "#d77923"),
    ("the_release_position", "release", "#16856b"),
    ("the_final_resting_one", "finish (shot gone)", "#8952b3"),
)


def place_keyframes():
    """Both feet (sole outline, ankle point, heading), the pelvis and the shot of each keyframe,
    after the controller's reset: the start_pose placement and the balance solve."""
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/h1_2_shotput_scene.xml"))
    data = mujoco.MjData(model)
    ctrl = WholeBodyShotPutController(model, data)
    kin = ctrl.kinematics
    out = []
    for name, label, colour in KEYFRAMES:
        params = ThrowTrajectoryParams.from_config(ROOT / "configs/waypoints" / f"{name}.json")
        ctrl.reset(params)
        pose = params.settings["start_pose"]
        feet = {}
        for side, body in (("left", kin.left_foot_body_id), ("right", kin.right_foot_body_id)):
            rot = data.xmat[body].reshape(3, 3)
            poly = ctrl.soles.outline[side][:, :2]
            local = np.c_[poly, np.full(len(poly), ctrl.soles.center[side][2])]
            feet[side] = {"sole": (data.xpos[body] + local @ rot.T)[:, :2], "ankle": data.xpos[body][:2].copy(),
                          "heading_deg": math.degrees(heading(rot))}
        pelvis = data.xmat[kin.pelvis_id].reshape(3, 3)
        out.append({"name": name, "label": label, "colour": colour, "feet": feet,
                    "planted": pose["planted_foot"], "holding": pose["holding_shot"],
                    "pelvis": data.qpos[:2].copy(), "pelvis_heading_deg": math.degrees(heading(pelvis)),
                    "shot": data.qpos[kin.shot_qpos_adr:kin.shot_qpos_adr + 2].copy()})
    return out


def arrow(ax, start, end, color=INK, lw=1.6, style="-|>", scale=14, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=scale, color=color, lw=lw, **kw))


def ring_arc(r_in, r_out, a0, a1, n=60):
    a = np.linspace(a0, a1, n)
    return np.vstack([np.c_[r_in * np.cos(a), r_in * np.sin(a)], np.c_[r_out * np.cos(a[::-1]), r_out * np.sin(a[::-1])]])


def main():
    keyframes = place_keyframes()
    half = math.radians(0.5 * SECTOR_ANGLE_DEG)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "svg.fonttype": "none",
                         "axes.edgecolor": "#c3ccd8", "xtick.color": "#56657a", "ytick.color": "#56657a"})
    fig, ax = plt.subplots(figsize=(16.5, 9.6), facecolor="white")
    ax.set_facecolor("white")
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 4.95)
    ax.set_ylim(-1.75, 1.75)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    # landing sector, with distance-past-the-rim arcs
    reach = 5.2
    ax.add_patch(Wedge((0, 0), reach, -math.degrees(half), math.degrees(half), width=reach - RADIUS_M,
                       facecolor=SECTOR_FILL, edgecolor="none", zorder=1))
    for sign in (1, -1):
        ax.plot([RADIUS_M * math.cos(half), reach * math.cos(half)],
                [sign * RADIUS_M * math.sin(half), sign * reach * math.sin(half)], color=SECTOR_EDGE, lw=1.8, zorder=2)
    for d in (1, 2, 3):
        r = RADIUS_M + d
        a = np.linspace(-half, half, 80)
        ax.plot(r * np.cos(a), r * np.sin(a), color=SECTOR_EDGE, lw=0.8, ls=(0, (4, 4)), alpha=0.55, zorder=2)
        ax.text(r * math.cos(half), r * math.sin(half) + 0.07, f"{d} m", color=SECTOR_EDGE, fontsize=9,
                ha="center", va="bottom")
    ax.text(3.75, 0.0, f"landing sector {SECTOR_ANGLE_DEG}°\n(arcs: distance past the rim)", color=SECTOR_EDGE,
            fontsize=10, weight="bold", ha="center", va="center", zorder=3)

    # circle, its diameter, stop board
    ax.add_patch(Circle((0, 0), RADIUS_M, facecolor=CIRCLE_FILL, edgecolor=CIRCLE_EDGE, lw=2.4, zorder=2))
    a_board = math.asin(BOARD_CHORD_M / (2 * RADIUS_M))
    ax.add_patch(Polygon(ring_arc(RADIUS_M, RADIUS_M + BOARD_WIDTH_M, -a_board, a_board), facecolor=BOARD,
                         edgecolor=BOARD_EDGE, lw=1.2, zorder=4))
    ax.annotate("stop board: 1.21 m chord, 0.10 m high\nfoul if a foot touches its top or beyond",
                xy=((RADIUS_M + BOARD_WIDTH_M) * math.cos(0.75 * a_board), (RADIUS_M + BOARD_WIDTH_M) * math.sin(0.75 * a_board)),
                xytext=(1.55, 1.3), fontsize=9.5, color=BOARD_EDGE, weight="bold",
                arrowprops=dict(arrowstyle="-", color=BOARD_EDGE, lw=1.0), zorder=6)
    arrow(ax, (-RADIUS_M, -1.33), (RADIUS_M, -1.33), color=GRAY, lw=1.2, style="<|-|>", scale=10)
    for x in (-RADIUS_M, RADIUS_M):
        ax.plot([x, x], [-1.41, -1.25], color=GRAY, lw=1.0, zorder=1)
    ax.text(0, -1.42, "circle: diameter 2.135 m (7 ft), radius R = 1.0675 m", ha="center", va="top", fontsize=9.5,
            color="#56657a", weight="bold")

    # glide-era zones along x (configs/experiments/glide.json and relatives)
    for x0, x1, text in ((-0.85, -0.75, "glide start"), (-0.10, 0.20, "centre / power"), (0.65, 0.90, "front delivery")):
        ax.plot([x0, x1], [-0.93, -0.93], color="#a78bc4", lw=3, solid_capstyle="butt", zorder=3)
        ax.text(0.5 * (x0 + x1), -0.88, f"{text}\nx {x0:+.2f}…{x1:+.2f}", ha="center", va="bottom", fontsize=7.5,
                color="#7b5aa6", zorder=3)
    ax.text(-0.98, -0.93, "glide zones", ha="right", va="center", fontsize=7.5, color="#7b5aa6", style="italic")

    # world frame and the heading convention
    arrow(ax, (0, 0), (1.42, 0), lw=2.2, scale=16, zorder=7)
    arrow(ax, (0, 0), (0, 1.42), lw=2.2, scale=16, zorder=7)
    ax.text(1.44, -0.07, "+x: toward the sector", fontsize=10, weight="bold", va="top")
    ax.text(0.05, 1.45, "+y: left, facing the sector", fontsize=10, weight="bold", va="bottom")
    ax.scatter([0], [0], s=36, color=INK, zorder=8)
    ax.text(-0.05, 0.06, "origin (0, 0): circle centre", fontsize=8.5, ha="right", va="bottom", zorder=8)
    c = np.array([-0.62, 0.42])                                # heading convention
    arrow(ax, tuple(c), tuple(c + (0.3, 0)), color=GRAY, lw=1.3, scale=10, zorder=7)
    a = np.linspace(0, math.radians(75), 40)
    ax.plot(c[0] + 0.2 * np.cos(a), c[1] + 0.2 * np.sin(a), color=GRAY, lw=1.1, zorder=7)
    arrow(ax, tuple(c + 0.2 * np.array([math.cos(math.radians(65)), math.sin(math.radians(65))])),
          tuple(c + 0.2 * np.array([math.cos(math.radians(75)), math.sin(math.radians(75))])), color=GRAY, lw=1.1,
          scale=9, zorder=7)
    ax.text(c[0] + 0.12, c[1] - 0.06, "heading: 0° = toward the sector,\n+ = counter-clockwise,\n−90° = facing −y",
            fontsize=8, color="#56657a", ha="center", va="top", zorder=7)

    # the keyframes' feet: left solid, right dashed; the planted foot's ankle ringed
    for kf in keyframes:
        for side, foot in kf["feet"].items():
            ax.add_patch(Polygon(foot["sole"], closed=True, facecolor=kf["colour"], alpha=0.22, edgecolor="none", zorder=5))
            ax.add_patch(Polygon(foot["sole"], closed=True, fill=False, edgecolor=kf["colour"], lw=1.6,
                                 ls="-" if side == "left" else (0, (3, 2)), zorder=6))
            if side == kf["planted"]:
                ax.scatter(*foot["ankle"], s=70, facecolor="white", edgecolor=kf["colour"], lw=1.8, zorder=7)
    start, turned = keyframes[0], keyframes[1]
    # start stance: pelvis heading and the shot in the hand
    p, h = start["pelvis"], math.radians(start["pelvis_heading_deg"])
    arrow(ax, tuple(p), (p[0] + 0.42 * math.cos(h), p[1] + 0.42 * math.sin(h)), color=start["colour"], lw=2.0, zorder=8)
    ax.scatter(*p, s=40, color=start["colour"], zorder=8)
    ax.annotate(f"start: pelvis heading {start['pelvis_heading_deg']:.0f}°\n(sideways, facing −y)",
                xy=(p[0] + 0.3 * math.cos(h), p[1] + 0.3 * math.sin(h)), xytext=(-1.32, -0.62), fontsize=8.5,
                color=start["colour"], weight="bold", arrowprops=dict(arrowstyle="-", color=start["colour"], lw=0.8),
                zorder=8)
    ax.scatter(*start["shot"], s=110, color=SHOT, edgecolor=INK, lw=1.2, zorder=9)
    ax.annotate("7.26 kg shot in the right hand", xy=tuple(start["shot"]), xytext=(-1.32, -0.3), fontsize=8.5,
                color="#855a00", weight="bold", arrowprops=dict(arrowstyle="-", color="#855a00", lw=0.8), zorder=9)
    # stance widths of the start and the power position, written along the ankle-to-ankle line
    for kf, side, f in ((start, -1, 0.45), (turned, 1, 0.7)):     # f: where along the line the label sits
        left, right = kf["feet"]["left"]["ankle"], kf["feet"]["right"]["ankle"]
        ax.plot([left[0], right[0]], [left[1], right[1]], color=kf["colour"], lw=1.1, ls=(0, (2, 2)), zorder=7)
        along = (left - right) / np.linalg.norm(left - right)
        mid = right + f * (left - right) + side * (0.04 if side > 0 else 0.07) * np.array([-along[1], along[0]])
        ax.text(*mid, f"{np.linalg.norm(left - right):.2f} m", fontsize=8.5, color=kf["colour"], weight="bold",
                rotation=math.degrees(math.atan2(along[1], along[0])), rotation_mode="anchor",
                ha="center", va="bottom" if side > 0 else "top", zorder=8)

    # the played-back put, if this checkout has it
    run = ROOT / "docs/latest_put"
    if (run / "metrics.json").exists():
        metrics = json.loads((run / "metrics.json").read_text())
        planned = json.loads((run / "summary.json").read_text())["landing"] if (run / "summary.json").exists() else None
        land = np.array(metrics["landing"]["xy_m"])
        ax.plot([0, land[0]], [0, land[1]], color=INK, lw=0.9, ls=(0, (1, 2)), zorder=3)
        ax.scatter(*land, s=110, color=SHOT, edgecolor=INK, lw=1.2, zorder=9)
        text = f"physics playback: lands {metrics['landing']['distance_past_rim_m']:.2f} m past the rim"
        if planned:
            ax.scatter(*planned["xy_m"], s=90, facecolor="white", edgecolor=INK, lw=1.2, zorder=9)
            text += f"\nplan (open circle): {planned['distance_past_rim_m']:.2f} m"
        ax.annotate(text + "\ndocs/latest_put", xy=tuple(land), xytext=(2.15, -1.62), fontsize=9,
                    weight="bold", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=9)

    # the pose-file keys that place a keyframe
    keys = ("POSE-FILE KEYS (configs/README.md)\n"
            "start_pose.planted_foot          right | left\n"
            "start_pose.planted_foot_xy_m     its ankle point [x, y]  (ringed)\n"
            "start_pose.planted_foot_heading_deg\n"
            "                                 0° = toward the sector, −90° = facing −y\n"
            "start_pose.other_foot            free | toe\n"
            "start_pose.other_foot_xy_m,      the other ankle point and heading, held\n"
            "  other_foot_heading_deg         there by the balance solve (or null)\n"
            "waypoints[].posture              joint angles (rad); a flat sole needs\n"
            "                                 hip_pitch + knee + ankle_pitch = 0")
    ax.text(0.47, -0.085, keys, fontsize=8.6, family="monospace", va="top", ha="left", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cbd5e1", lw=1.0))

    handles = [Line2D([0], [0], color=c, lw=6, alpha=0.45, label=f"{label}: {name}.json")
               for name, label, c in KEYFRAMES]
    handles += [Line2D([0], [0], color=INK, lw=1.4, label="left foot (solid outline)"),
                Line2D([0], [0], color=INK, lw=1.4, ls=(0, (3, 2)), label="right foot (dashed outline)"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=INK, markersize=8,
                       label="planted foot's ankle point (start_pose.planted_foot_xy_m)"),
                Line2D([0], [0], color=start["colour"], lw=1.1, ls=(0, (2, 2)),
                       label="ankle to ankle: stance width (start, power position)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.075), fontsize=9, framealpha=1.0,
              title="keyframe feet, as the controller places them (start_pose, then the balance solve)",
              title_fontsize=9, alignment="left")

    ax.set_xlabel("world x [m]  (toward the sector)")
    ax.set_ylabel("world y [m]  (left)")
    ax.set_title("Shot-put arena, world frame and the keyframe stances (top view)", fontsize=15, weight="bold",
                 loc="left", pad=12)
    fig.tight_layout()
    for suffix in ("svg", "png"):
        out = ROOT / f"docs/shotput_arena_layout.{suffix}"
        fig.savefig(out, format=suffix, dpi=180 if suffix == "png" else None, facecolor="white", bbox_inches="tight")
        print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
