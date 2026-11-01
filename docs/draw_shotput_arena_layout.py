"""Generate the top-down IAAF shot-put arena and robot stance configuration diagram.

From shotputter/: python docs/draw_shotput_arena_layout.py
"""

import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Color palette matching planar_leg_ik
BLUE = "#2874ba"
LIGHT_BLUE = "#e8f1fb"
ORANGE = "#d77923"
LIGHT_ORANGE = "#fdf1e7"
GREEN = "#16856b"
LIGHT_GREEN = "#e7f6f2"
PURPLE = "#8952b3"
LIGHT_PURPLE = "#f3ebf9"
INK = "#203149"
GRAY = "#8e9bae"
LIGHT_GRAY = "#e2e7ef"
BG_COLOR = "#f6f8fc"
SECTOR_FILL = "#fdf8ee"
CIRCLE_FILL = "#ffffff"
TOEBOARD_COLOR = "#d9534f"


def draw_arrow(ax, start, end, color=INK, lw=1.6, mutation_scale=14, **kwargs):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=mutation_scale,
            color=color,
            lw=lw,
            **kwargs,
        )
    )


def draw_double_arrow(ax, start, end, color=GRAY, lw=1.2, mutation_scale=10, **kwargs):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="<->",
            mutation_scale=mutation_scale,
            color=color,
            lw=lw,
            **kwargs,
        )
    )


def draw_foot(ax, center_x, center_y, yaw_rad, length=0.234, width=0.085,
              ankle_offset_from_heel=0.060, color=BLUE, alpha=0.85, label=None, zorder=5):
    """
    Draw a top-down footprint oriented at yaw_rad (0 = points toward +x).
    ankle_offset_from_heel: distance from back of heel to ankle pivot.
    """
    # Foot-local coordinates (heel at -ankle_offset, toe at length - ankle_offset)
    x_back = -ankle_offset_from_heel
    x_front = length - ankle_offset_from_heel
    y_half = width / 2.0
    
    # Rounded rectangular shoe profile
    corners = np.array([
        [x_back + 0.02, -y_half],
        [x_front - 0.03, -y_half],
        [x_front, -y_half + 0.02],
        [x_front, y_half - 0.02],
        [x_front - 0.03, y_half],
        [x_back + 0.02, y_half],
        [x_back, y_half - 0.02],
        [x_back, -y_half + 0.02],
    ])
    
    # Rotate by yaw
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, -s], [s, c]])
    rot_corners = corners @ R.T + np.array([center_x, center_y])
    
    poly = Polygon(rot_corners, closed=True, facecolor=color, edgecolor=INK,
                   alpha=alpha, lw=1.5, zorder=zorder)
    ax.add_patch(poly)
    
    # Ankle pivot dot
    ax.scatter([center_x], [center_y], s=35, color="white", edgecolor=INK, lw=1.2, zorder=zorder + 1)
    
    # Direction notch / line toward toes
    toe_dir = np.array([math.cos(yaw_rad), math.sin(yaw_rad)])
    toe_tip = np.array([center_x, center_y]) + toe_dir * (x_front * 0.85)
    ax.plot([center_x, toe_tip[0]], [center_y, toe_tip[1]], color=INK, lw=1.0, zorder=zorder + 1)
    
    if label:
        offset_dir = np.array([-math.sin(yaw_rad), math.cos(yaw_rad)])
        lbl_pos = np.array([center_x, center_y]) + offset_dir * 0.12
        ax.text(lbl_pos[0], lbl_pos[1], label, fontsize=9.5, weight="bold",
                color=color, ha="center", va="center", zorder=zorder + 2)


def main():
    R_circle = 1.0675
    theta_sector = math.radians(34.92)  # 34.92 deg total
    half_sector = theta_sector / 2.0    # 17.46 deg

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "svg.fonttype": "none",
    })

    fig = plt.figure(figsize=(19, 10.5), facecolor=BG_COLOR)
    
    # Header
    fig.text(0.04, 0.955, "IAAF Shot Put Arena Geometry & Robot Stance Configuration",
             fontsize=23, weight="bold", color=INK)
    fig.text(0.04, 0.925,
             "World Coordinates  ·  Circular Ring & Sector Dimensions  ·  standing_sideways.json vs. Athletic Power Position",
             fontsize=12.5, color="#5c6b7e")

    # =========================================================================
    # Panel 1: Complete World Arena Layout (Macro View)
    # =========================================================================
    ax1 = fig.add_axes([0.04, 0.10, 0.44, 0.78])
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.6, 3.8)
    ax1.set_ylim(-2.1, 2.1)
    ax1.set_facecolor("#ffffff")
    ax1.set_title("1  ·  World Coordinate Frame & IAAF Field Dimensions",
                  loc="left", fontsize=14, weight="bold", pad=12)

    # Sector fan background
    sector_len = 3.6
    sector_pts = [[0, 0]]
    for angle in np.linspace(-half_sector, half_sector, 40):
        sector_pts.append([sector_len * math.cos(angle), sector_len * math.sin(angle)])
    sector_pts.append([0, 0])
    ax1.add_patch(Polygon(sector_pts, facecolor=SECTOR_FILL, edgecolor="#ecd8b5", lw=1.2, zorder=1))

    # Sector lines
    ax1.plot([0, sector_len * math.cos(half_sector)], [0, sector_len * math.sin(half_sector)],
             color=ORANGE, lw=2.0, zorder=2, label="Sector boundary (+17.46°)")
    ax1.plot([0, sector_len * math.cos(-half_sector)], [0, sector_len * math.sin(-half_sector)],
             color=ORANGE, lw=2.0, zorder=2, label="Sector boundary (−17.46°)")

    # Sector angle arc annotation
    arc_rad = 2.2
    arc_angles = np.linspace(-half_sector, half_sector, 50)
    ax1.plot(arc_rad * np.cos(arc_angles), arc_rad * np.sin(arc_angles), color=ORANGE, lw=1.5, ls="--", zorder=3)
    ax1.text(arc_rad + 0.12, 0.0, "34.92° IAAF\nLanding Sector", color=ORANGE, fontsize=10, weight="bold", va="center")

    # Throwing circle
    circle = Circle((0, 0), R_circle, facecolor="#f0f4fa", edgecolor=BLUE, lw=2.5, zorder=3)
    ax1.add_patch(circle)

    # Circle diameter / center divider line (y-axis through center)
    ax1.plot([0, 0], [-R_circle - 0.25, R_circle + 0.25], color=GRAY, lw=1.4, ls="--", zorder=4)
    # Circle midline extensions (standard IAAF 0.75m side lines)
    ax1.plot([0, 0], [R_circle, R_circle + 0.75], color=BLUE, lw=2.2, zorder=4)
    ax1.plot([0, 0], [-R_circle, -R_circle - 0.75], color=BLUE, lw=2.2, zorder=4)

    # Toe board / stop board (curved arc at the front +x)
    board_angles = np.linspace(-math.asin(0.61 / R_circle), math.asin(0.61 / R_circle), 30)
    inner_arc = np.column_stack([R_circle * np.cos(board_angles), R_circle * np.sin(board_angles)])
    outer_arc = np.column_stack([(R_circle + 0.10) * np.cos(board_angles[::-1]), (R_circle + 0.10) * np.sin(board_angles[::-1])])
    board_poly = np.vstack([inner_arc, outer_arc])
    ax1.add_patch(Polygon(board_poly, facecolor=TOEBOARD_COLOR, edgecolor="#900", lw=1.5, zorder=5))
    ax1.text(R_circle + 0.16, 0.45, "Toe Board (Stop Board)\nLength: 1.22 m · Height: 0.10 m\nFOUL if foot touches top/beyond",
             color="#a00", fontsize=9.5, weight="bold")

    # World coordinate axes arrows at (0, 0)
    draw_arrow(ax1, (0, 0), (1.5, 0), color=INK, lw=2.5, mutation_scale=16, zorder=6)
    draw_arrow(ax1, (0, 0), (0, 1.5), color=INK, lw=2.5, mutation_scale=16, zorder=6)
    ax1.scatter([0], [0], s=60, color=INK, zorder=7)
    ax1.text(1.55, 0.05, "+x (Throwing Direction)", fontsize=11, weight="bold", color=INK)
    ax1.text(0.06, 1.55, "+y (Left Lateral)", fontsize=11, weight="bold", color=INK)
    ax1.text(-0.06, -0.15, "World Origin (0, 0)\nCircle Center", fontsize=9.5, ha="right", color=INK)

    # Annotate Circle Dimensions
    draw_double_arrow(ax1, (-R_circle, -1.35), (R_circle, -1.35), color=GRAY, lw=1.4)
    ax1.plot([-R_circle, -R_circle], [-R_circle, -1.45], ":", color=GRAY, lw=1)
    ax1.plot([R_circle, R_circle], [0, -1.45], ":", color=GRAY, lw=1)
    ax1.text(0, -1.48, "Diameter: 2.135 m (7 ft)  ·  Radius R = 1.0675 m",
             ha="center", va="top", fontsize=10.5, weight="bold", color=GRAY)

    # Circle Zones Annotations
    ax1.text(-0.75, 0.85, "Glide Start Zone\n(x ≈ -0.75 to -0.85 m)", fontsize=9.5,
             color=PURPLE, weight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT_PURPLE, ec=PURPLE, lw=0.8))
    ax1.text(0.0, -0.85, "Center Power Zone\n(x ≈ -0.10 to +0.20 m)", fontsize=9.5,
             color=BLUE, weight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT_BLUE, ec=BLUE, lw=0.8))
    ax1.text(0.70, 0.85, "Front Delivery Zone\n(x ≈ +0.65 to +0.90 m)", fontsize=9.5,
             color=GREEN, weight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT_GREEN, ec=GREEN, lw=0.8))

    # Grid & ticks
    ax1.set_xlabel("World x [meters] (down-sector)", fontsize=11, labelpad=6)
    ax1.set_ylabel("World y [meters] (cross-sector)", fontsize=11, labelpad=6)
    ax1.grid(True, linestyle=":", alpha=0.5, color="#cad2de")

    # =========================================================================
    # Panel 2: Detailed Circle Stance & Config Parameter Mapping
    # =========================================================================
    ax2 = fig.add_axes([0.53, 0.10, 0.43, 0.78])
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.25, 1.35)
    ax2.set_ylim(-1.25, 1.25)
    ax2.set_facecolor("#ffffff")
    ax2.set_title("2  ·  Foot Stance & Config Parameters inside the Circle",
                  loc="left", fontsize=14, weight="bold", pad=12)

    # Circle background in panel 2
    circle2 = Circle((0, 0), R_circle, facecolor="#fafcff", edgecolor=BLUE, lw=2.2, zorder=2)
    ax2.add_patch(circle2)
    ax2.plot([0, 0], [-R_circle, R_circle], "--", color=LIGHT_GRAY, lw=1.2, zorder=2)
    ax2.plot([-R_circle, R_circle], [0, 0], "--", color=LIGHT_GRAY, lw=1.2, zorder=2)

    # Toe board visual
    board_poly2 = np.vstack([inner_arc, outer_arc])
    ax2.add_patch(Polygon(board_poly2, facecolor=TOEBOARD_COLOR, edgecolor="#900", lw=1.2, zorder=3))

    # --- Stance A: Actual standing_sideways.json (Current Baseline) ---
    # In standing_sideways: pelvis_yaw_rad = -pi/2 (robot faces world -y).
    # Robot left hip is at world x = +0.163, y = 0.0. Feet point toward -y (yaw = -pi/2).
    lf_x_side, lf_y_side = 0.163, 0.000
    rf_x_side, rf_y_side = -0.163, 0.000
    foot_yaw_side = -math.pi / 2.0  # points toward -y

    draw_foot(ax2, lf_x_side, lf_y_side, foot_yaw_side, color=BLUE, label="Left Foot\n(x=+0.163)")
    draw_foot(ax2, rf_x_side, rf_y_side, foot_yaw_side, color=PURPLE, label="Right Foot\n(x=-0.163)")

    # Pelvis Marker & Heading Arrow for standing_sideways
    ax2.scatter([0.0], [0.0], s=120, color=INK, zorder=7, marker="o")
    draw_arrow(ax2, (0, 0), (0, -0.45), color=INK, lw=2.2, mutation_scale=15, zorder=8)
    ax2.text(0.04, -0.40, "Pelvis Heading\nyaw = -1.571 rad (-90°)\n(Facing -y sideways)",
             fontsize=9.5, weight="bold", color=INK)
    ax2.text(0.03, 0.06, "Pelvis (0.0, 0.0)", fontsize=10, weight="bold", color=INK)

    # Dimension: Hip-to-hip / Ankle-to-ankle Stance Width in standing_sideways
    draw_double_arrow(ax2, (-0.163, 0.18), (0.163, 0.18), color=INK, lw=1.3)
    ax2.plot([-0.163, -0.163], [0, 0.22], ":", color=GRAY)
    ax2.plot([0.163, 0.163], [0, 0.22], ":", color=GRAY)
    ax2.text(0.0, 0.21, "Natural Stance Width: 0.326 m\n(2 × hip offset 0.163 m)",
             fontsize=9, weight="bold", ha="center", color=INK)

    # Shot & Hand Position
    shot_x, shot_y = -0.1899, -0.0299
    ax2.scatter([shot_x], [shot_y], s=160, color="#d4a017", edgecolor=INK, lw=1.5, zorder=9)
    ax2.text(shot_x - 0.08, shot_y - 0.12, "Shot & Hand\n(-0.19, -0.03) m\n(Tucked at neck)",
             fontsize=9, weight="bold", color="#855a00")

    # --- Stance B: Proposed Athletic Power Position (Future Glide Destination) ---
    # Athletic power position has wide base: Right foot near center (turned ~60 deg),
    # Left foot forward toward board (staggered slightly +y to open hips).
    rf_power_x, rf_power_y = -0.05, -0.18
    rf_power_yaw = -math.pi / 3.0  # -60 deg
    lf_power_x, lf_power_y = 0.65, 0.18
    lf_power_yaw = -math.pi / 12.0  # -15 deg

    draw_foot(ax2, rf_power_x, rf_power_y, rf_power_yaw, color=ORANGE, alpha=0.35)
    draw_foot(ax2, lf_power_x, lf_power_y, lf_power_yaw, color=GREEN, alpha=0.35)

    # Label the proposed power stance
    ax2.plot([rf_power_x, lf_power_x], [rf_power_y, lf_power_y], "--", color="#16856b", lw=1.6, alpha=0.7)
    ax2.text(0.30, -0.05, "Athletic Power Stance (Roadmap)\nStance Spread ≈ 0.75 m · Heel-Toe Stagger",
             fontsize=9.5, color=GREEN, weight="bold", rotation=25, alpha=0.9, ha="center")

    # Explanatory Parameter Callout Box
    props = dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#cbd5e1", lw=1.2)
    info_text = (
        "CONFIG PARAMETER REFERENCE:\n"
        "────────────────────────────────────────────\n"
        "• parameters.initial_pelvis_x_m :\n"
        "   Translates pelvis along World x (+x = sector).\n"
        "• initial_base.pelvis_y_m :\n"
        "   Translates pelvis laterally (+y = left side).\n"
        "• initial_base.pelvis_yaw_rad :\n"
        "   0.0 = face +x (sector)  |  -1.571 = face -y (sideways)\n"
        "   +3.142 = face -x (rear-facing glide start)\n"
        "• initial_base.align_foot : 'lowest' / 'left' / 'right'\n"
        "   Auto-computes vertical z drop so sole rests at z=0.\n"
        "• postures.initial : joint angles in radians.\n"
        "   Leg pitch: hip_pitch + knee + ankle_pitch = 0\n"
        "   (use solve_planar_leg_ik(dx, dz) for exact foot reach!)"
    )
    ax2.text(-1.18, -1.18, info_text, fontsize=8.8, va="bottom", ha="left",
             bbox=props, fontfamily="monospace", color=INK)

    # Grid & ticks
    ax2.set_xlabel("World x [meters]", fontsize=11, labelpad=6)
    ax2.set_ylabel("World y [meters]", fontsize=11, labelpad=6)
    ax2.grid(True, linestyle=":", alpha=0.5, color="#cad2de")

    # Legend for Panel 2
    legend_elements = [
        matplotlib.lines.Line2D([0], [0], marker="s", color="w", markerfacecolor=BLUE, markersize=10, label="Left Foot (standing_sideways)"),
        matplotlib.lines.Line2D([0], [0], marker="s", color="w", markerfacecolor=PURPLE, markersize=10, label="Right Foot (standing_sideways)"),
        matplotlib.lines.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d4a017", markersize=11, label="7.26 kg Shot at right hand"),
        matplotlib.lines.Line2D([0], [0], marker="s", color="w", markerfacecolor=GREEN, alpha=0.5, markersize=10, label="Ideal Power Stance (Phase A)"),
        matplotlib.lines.Line2D([0], [0], color=TOEBOARD_COLOR, lw=3, label="Toe Board Barrier"),
    ]
    ax2.legend(handles=legend_elements, loc="upper left", fontsize=9, framealpha=0.92)

    # Save SVG and PNG
    out_svg = ROOT / "docs/shotput_arena_layout.svg"
    out_png = ROOT / "docs/shotput_arena_layout.png"
    plt.savefig(out_svg, format="svg", bbox_inches="tight")
    plt.savefig(out_png, format="png", dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_svg}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
