"""Draw the trajectory optimization's initial guess against time, for the deck's initial-guess slide.

One TikZ figure (docs/initial_guess_figure.tex, written by this script): three joints of the first
initial guess (src/traj_opt.py initial_guess, from configs/trajopt/optimization.yaml) at every knot,
the four keyframes they pass through, and the time grid itself: one tick per knot t_k, the three
phases with their first-guess durations, the steps finer next to the release. Before the release
the joints follow the natural cubic spline through the first three keyframes; after it, a cubic
Hermite curve takes them from the release speed to rest in the end keyframe's pose.

The figure file compiles on its own, like docs/technical_setup_figures.tex, and the deck \\input's it.

From shotputter/:
    python docs/draw_initial_guess.py                       # writes docs/initial_guess_figure.tex
    cd docs && pdflatex initial_guess_figure.tex && pdfcrop initial_guess_figure.pdf initial_guess_figure.pdf
"""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.traj_opt import ThrowModel, ThrowProblem, check_config, default_config, initial_guess, measure_cradle  # noqa: E402

OUT = ROOT / "docs/initial_guess_figure.tex"
JOINTS = (     # joint, label, colour, line width, where its label sits: (s, degrees above the curve, anchor)
    ("right_elbow_joint", "right elbow", "titlered", "0.9pt", (1.20, 8.0, "above right")),   # the put
    ("right_knee_joint", "right knee", "black", "0.6pt", (0.18, 0.0, "right")),             # the leg drive
    ("torso_joint", "torso", "black!45", "0.6pt", (1.60, -4.0, "below")),                   # the twist
)
PHASES = ("turn", "strike", "follow-through")
X_PER_S = 3.5                      # cm per second of the plan
Y_PER_DEG = 0.0085                 # cm per degree
Y_LO, Y_HI = -60.0, 150.0          # degrees shown

HEADER = r"""% =================================================================================================
%  The initial guess against time: the figure of the deck's initial-guess slide
% =================================================================================================
%
%  WRITTEN BY docs/draw_initial_guess.py: change that script and run it again (python
%  docs/draw_initial_guess.py, from shotputter/), not this file. It builds the first initial guess
%  of the trajectory optimization exactly as a solve starts from it (src/traj_opt.py initial_guess,
%  configs/trajopt/optimization.yaml) and draws three of its joints at every knot, the four keyframes
%  they pass through, and one tick per knot: @KNOTS@ knots, steps from @STEP_MIN@ to @STEP_MAX@ ms with
%  the first-guess durations @DURATIONS@ s.
%
%  The deck reads this same file (\input{../docs/initial_guess_figure}, through the standalone
%  package). Build it alone, from shotputter/docs:
%      pdflatex initial_guess_figure.tex
%      pdfcrop initial_guess_figure.pdf initial_guess_figure.pdf
% =================================================================================================
\documentclass[beamer,10pt,aspectratio=169]{standalone}   % the deck's class, font size and shape
\usecolortheme{beaver}                                     % the deck's colours
\colorlet{titlered}{darkred!80!black}                      % as the deck defines it
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\begin{document}
\begin{standaloneframe}%
\begin{tikzpicture}[figlabel/.style={font=\tiny, inner sep=1pt}, line join=round]
"""
FOOTER = "\\end{tikzpicture}%\n\\end{standaloneframe}\n\\end{document}\n"


def build_guess():
    """The first start's initial guess, exactly as a solve begins from it: the problem, the poses
    (N + 1 x 33) and the phase durations (s)."""
    config = check_config(default_config())
    problem = ThrowProblem(ThrowModel(measure_cradle(config), config), config)
    X, _, _, _, dur = problem.unpack(initial_guess(problem))
    return problem, X, dur


def figure(problem, X, dur):
    """The TikZ lines of the picture."""
    t = problem.times(dur)
    knots = problem.keyframe_knots                      # k = 0, N_1, r, N
    names = [problem.tm.m.joint(int(j)).name for j in problem.tm.kin.act_joint_ids[:27]]
    phases = list(zip((0, problem.na, problem.r), (problem.na, problem.r, problem.N), (problem.na, problem.nb, problem.nf)))
    xs = lambda seconds: X_PER_S * seconds
    ys = lambda degrees: Y_PER_DEG * (degrees - Y_LO)
    top, width = ys(Y_HI), xs(t[-1])
    hat = lambda a: f"$\\hat{{\\mathbf x}}_{a}$"
    out = []
    add = out.append
    # the strike in a light band, the zero line, the angle scale
    add(f"\\fill[black!6] ({xs(t[problem.na]):.3f},0) rectangle ({xs(t[problem.r]):.3f},{top:.3f});")
    add(f"\\draw[black!25, line width=0.3pt] (0,{ys(0):.3f}) -- ({width:.3f},{ys(0):.3f});")
    for deg in (0, 100):
        add(f"\\draw[line width=0.4pt] (0,{ys(deg):.3f}) -- ++(-0.07,0) node[figlabel, left] {{{deg}\\textdegree}};")
    add(f"\\draw[line width=0.4pt] (0,0) -- (0,{top:.3f});")
    # the keyframes: a dashed line at each one's knot
    for a, k in enumerate(knots, start=1):
        add(f"\\draw[densely dashed, black!50, line width=0.4pt] ({xs(t[k]):.3f},0) -- ({xs(t[k]):.3f},{top:.3f})"
            f" node[figlabel, above, text=black] {{{hat(a)}}};")
    # the curves: the guess at every knot, the keyframe values on them, and their names
    for name, label, colour, width_pt, (when, dy, anchor) in JOINTS:
        deg = np.degrees(X[:, 6 + names.index(name)])
        add(f"% {label} ({name}) at the {len(t)} knots")
        add(f"\\draw[{colour}, line width={width_pt}] plot coordinates {{"
            + " ".join(f"({xs(tk):.3f},{ys(dk):.3f})" for tk, dk in zip(t, deg)) + "};")
        for k in knots:
            add(f"\\fill[{colour}] ({xs(t[k]):.3f},{ys(deg[k]):.3f}) circle (1.3pt);")
        add(f"\\node[figlabel, {anchor}, text={colour}] at ({xs(when):.3f},{ys(np.interp(when, t, deg) + dy):.3f}) {{{label}}};")
    # the time grid: one tick per knot, each phase's duration and step count under it
    add(f"\\draw[line width=0.4pt] (0,0) -- ({width:.3f},0) node[figlabel, right] {{$t$}};")
    add("\\foreach \\x in {" + ",".join(f"{xs(tk):.3f}" for tk in t) + "}")
    add("  \\draw[line width=0.3pt] (\\x,0) -- (\\x,-0.09);")
    for (lo, hi, count), phase, T in zip(phases, PHASES, dur):
        add(f"\\node[figlabel, below, align=center] at ({0.5 * (xs(t[lo]) + xs(t[hi])):.3f},-0.08) "
            f"{{{phase}, {T:.1f}\\,s\\\\{count} steps}};")
    # which piece is which: the spline through the first three keyframes, the Hermite curve to rest
    add(f"\\node[figlabel, text=black!70, align=center] at ({0.5 * xs(t[knots[1]]) + 0.05:.3f},{ys(132):.3f}) "
        f"{{natural cubic spline\\\\through {hat(1)}, {hat(2)}, {hat(3)}}};")
    add(f"\\node[figlabel, text=black!70, align=center] at ({xs(0.5 * (t[knots[2]] + t[-1])) + 0.62:.3f},{ys(132):.3f}) "
        f"{{cubic Hermite: release\\\\speed $\\to$ rest in {hat(4)}}};")
    return out


def main():
    problem, X, dur = build_guess()
    steps = problem.steps(dur)
    header = (HEADER.replace("@KNOTS@", str(problem.N + 1))
              .replace("@STEP_MIN@", f"{1e3 * steps.min():.1f}").replace("@STEP_MAX@", f"{1e3 * steps.max():.1f}")
              .replace("@DURATIONS@", ", ".join(f"{d:.2f}" for d in dur)))
    OUT.write_text(header + "\n".join(figure(problem, X, dur)) + "\n" + FOOTER)
    print(f"wrote {OUT.relative_to(ROOT)}: {problem.N + 1} knots, durations {np.round(dur, 3)} s, "
          f"steps {1e3 * steps.min():.1f} to {1e3 * steps.max():.1f} ms")


if __name__ == "__main__":
    main()
