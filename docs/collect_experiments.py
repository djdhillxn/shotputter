"""Collect the paper's experiments into the files the paper and the slides read.

For every setting in configs/trajopt/experiments/ (E1: maximum distance with every body motor at 100,
80 and 60 % strength, robot.motor_strength, in the plan and in physics; E2: five target distances at
least effort) this reads the run in its
output.dir (each start's summary.json and config.yaml, and metrics.json once --play has replayed
it), picks the start to report and writes, in docs/experiments/:

    e1.csv     E1, one row per cap (60, 80, 100 %), every metric: the figure's dashed line
    e2.csv     E2, one row per target, then the 100 % run as the curve's end point: its solid line
    table.tex  the paper's Table tab:experiments as a whole tabular, for \\input in its table float

A setting not solved yet is left out of the CSVs and is a \\tbd row in the table, so the paper and
the slides build while the sweep is still running.

The start reported for a setting: of its starts that pass the optimizer's own test (largest
constraint violation below selection.max_violation, trusted between knots) and that, replayed in
physics, release on command near the planned time, never touch the shot again after release, stand
(never fall, and end still with only the soles on the floor: metrics.json's stood), keep both feet
inside the circle and land inside the sector, the one that throws farthest in physics (E1) or has the
lowest objective (E2). "valid" in the CSV counts those starts. If none passes, the start best.json
takes is reported (of the starts that pass the optimizer's test, the farthest plan, or for E2 the
lowest objective) with a note (and a dagger in the table).
Planned numbers come from summary.json (D_plan, and E = sum_k dt_k |tau_k / tau_max|^2), physics
numbers from metrics.json (D_phys and the release speed, elevation and height).

From shotputter/ (run_experiments.sh ends with it):
    python docs/collect_experiments.py
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.configuration import load_yaml, repo_path  # noqa: E402

SECTOR_HALF_ANGLE_DEG = 17.46        # World Athletics: the landing sector is 34.92 deg wide
RELEASE_TIME_TOLERANCE_S = 0.025     # separation time relative to the planned release
COLUMNS = ("setting", "cap_pct", "target_m", "start", "starts", "valid",
           "D_plan", "D_phys", "v_rel", "theta_rel", "z_rel", "v_rel_plan", "theta_rel_plan", "z_rel_plan",
           "E", "t_rel", "T_turn", "T_strike", "T_follow", "follow_set_by",
           "fell", "stood", "feet_radius_m", "sector_deg", "note")


def settings(config_dir):
    """Each experiment config: its name, cap (the motors' strength, %), target (None for E1), run folder."""
    out = []
    for path in sorted(Path(config_dir).glob("*.yaml")):
        cfg = load_yaml(path)
        objective = cfg["objective"]
        out.append({"setting": path.stem, "cap_pct": round(100 * cfg["robot"]["motor_strength"]),
                    "target_m": objective["target_distance_m"] if objective["kind"] == "target_distance" else None,
                    "tolerance_m": objective["target_tolerance_m"], "run": repo_path(cfg["output"]["dir"])})
    return out


def physics_problem(m):
    """Why a replay does not count (None when it does)."""
    if m is None:
        return "not replayed"
    if m["error"]:
        return f"error: {m['error']}"
    if "stood" not in m:
        return "replayed before the standing and shot-touch checks: --play it again"
    release = m.get("release")
    if not release:
        return "shot not released"
    reason = m.get("release_reason")
    if reason != "commanded_release":
        return "grip loss" if reason == "grip_loss" else "release was not commanded"
    actual, planned = release.get("time_after_start_s"), release.get("planned_time_s")
    if not all(type(t) in (int, float) and math.isfinite(t) for t in (actual, planned)):
        return "release timing unavailable"
    if not planned - RELEASE_TIME_TOLERANCE_S <= actual <= planned + RELEASE_TIME_TOLERANCE_S:
        return "released outside the timing window"
    if m["shot_touched_robot_after_release"]:
        return "the shot touched the robot after release"

    landing = m.get("landing")
    if landing is None or not landing["measured"]:
        return "shot did not land"
    if m["fell"]:
        return "fell"
    if not m["stood"]:
        return ("ended with more than its soles on the floor" if m["end"]["floor_touched_by"]
                else "not still at the end")
    if not m["feet_inside_circle"]:
        return "a foot outside the circle"
    if abs(landing["sector_angle_deg"]) > SECTOR_HALF_ANGLE_DEG:
        return "landed outside the sector"
    return None


def start_row(folder):
    """One start: its row, whether it passes the optimizer's test, why physics does not count, its objective."""
    s = json.loads((folder / "summary.json").read_text())
    path = folder / "metrics.json"
    m = json.loads(path.read_text()) if path.exists() else None
    limit = load_yaml(folder / "config.yaml")["selection"]["max_violation"]
    plan_ok = max(s["violations"].values()) < limit and s["between_knots"]["trusted"]
    t, rel = s["timing"], s["release"]
    row = {"start": int(folder.name.split("_")[-1]), "D_plan": s["landing"]["distance_past_rim_m"],
           "v_rel_plan": rel["speed_m_s"], "theta_rel_plan": rel["elevation_deg"], "z_rel_plan": rel["pos_m"][2],
           "E": s["torque_integral_s"], "t_rel": t["release_s"], "T_turn": t["turn"]["duration_s"],
           "T_strike": t["strike"]["duration_s"], "T_follow": t["follow"]["duration_s"],
           "follow_set_by": t["follow"]["set_by"]}
    if m is not None and m.get("landing") is not None and m.get("release"):
        row.update(D_phys=m["landing"]["distance_past_rim_m"], v_rel=m["release"]["speed_m_s"],
                   theta_rel=m["release"]["elevation_deg"], z_rel=m["release"]["pos_m"][2],
                   sector_deg=m["landing"]["sector_angle_deg"])
    if m is not None:
        row.update(fell=int(m["fell"]), stood=int(m["stood"]) if "stood" in m else None,
                   feet_radius_m=m["feet_max_radius_m"])
    return row, plan_ok, physics_problem(m), s["objective"]["total"]


def pick(run, farthest=True):
    """The start to report for a run folder (None before it is solved), with starts, valid and note.
    Of the valid starts (they pass the optimizer's test and the physics checks), the one that throws
    farthest in physics; with farthest False (a target distance), the one with the lowest objective.
    If none is valid, the one best.json takes: the farthest plan (or the lowest objective) of the
    starts that pass the optimizer's test."""
    starts = [start_row(d) for d in sorted(Path(run).glob("start_*")) if (d / "summary.json").exists()]
    if not starts:
        return None
    valid = [st for st in starts if st[1] and st[2] is None]
    pool = valid or [st for st in starts if st[1]] or starts
    distance = "D_phys" if valid else "D_plan"
    row, plan_ok, problem, _ = (max(pool, key=lambda st: st[0][distance]) if farthest
                                else min(pool, key=lambda st: st[3]))
    note = "" if valid else (problem if plan_ok else "no start passes the optimizer's test")
    return dict(row, starts=len(starts), valid=len(valid), note=note)


def write_csv(path, rows):
    """One row per setting; missing numbers are nan (pgfplots skips them), and text has no commas
    (pgfplots splits every comma)."""
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        out.writeheader()
        for row in rows:
            out.writerow({key: "nan" if row.get(key) is None else str(row[key]).replace(",", ";") for key in COLUMNS})


TABLE_HEAD = r"""\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
Setting & $D_{\mathrm{plan}}$ & $D_{\mathrm{phys}}$ & $v_{\mathrm{rel}}$ & $\theta_{\mathrm{rel}}$ & $z_{\mathrm{rel}}$ & $E$ \\
 & (m) & (m) & (m/s) & ($^\circ$) & (m) & (s) \\
\midrule"""


def table_tex(e1, e2):
    """The paper's table (tab:experiments) as a whole tabular, as the paper has it: the torque caps
    from 100 % down, a rule, the targets from the farthest down, each group under its italic name.
    Whole, because \\input inside a tabular leaves a stray cell behind it, which breaks the
    \\bottomrule after it."""
    def line(label, row):
        if row is None:
            return f"{label} & " + " & ".join([r"\tbd{--}"] * 6) + r" \\"
        cells = [(row["D_plan"], 2), (row.get("D_phys"), 2), (row.get("v_rel"), 2), (row.get("theta_rel"), 1),
                 (row.get("z_rel"), 2), (row["E"], 2)]
        mark = "" if row["valid"] else r"$^\dagger$"
        return f"{label}{mark} & " + " & ".join("--" if v is None else f"${v:.{p}f}$" for v, p in cells) + r" \\"
    lines = ["% WRITTEN BY docs/collect_experiments.py from the runs of configs/trajopt/experiments/: run it",
             "% again (python docs/collect_experiments.py), do not edit. A dagger marks a setting none of whose",
             "% starts passed the physics checks (its csv row says why); \\tbd{--} a setting not solved",
             "% yet; -- one not replayed yet.", TABLE_HEAD]
    lines.append(r"\multicolumn{7}{@{}l}{\emph{Maximum distance at a torque cap}} \\")
    lines += [line(rf"${s['cap_pct']}\%$", s["row"]) for s in sorted(e1, key=lambda s: -s["cap_pct"])]
    lines += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Least effort for a target distance}} \\"]
    lines += [line(rf"$D^*{{=}}{s['target_m']:.1f}$\,m", s["row"]) for s in sorted(e2, key=lambda s: -s["target_m"])]
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines) + "\n"


def report(e1, e2):
    """What the run shows, in the terminal: the rows, the ratios the text quotes, and sanity checks."""
    print(f"{'setting':16s} start valid  D_plan  D_phys  v_rel  theta  z_rel    E   T_follow  note")
    for s in e1 + e2:
        r = s["row"]
        if r is None:
            print(f"{s['setting']:16s} (not solved yet)")
            continue
        f = lambda key, p: "  --" if r.get(key) is None else f"{r[key]:.{p}f}"
        print(f"{s['setting']:16s} {r['start']:5d}  {r['valid']}/{r['starts']}  {f('D_plan', 2):>6s}  {f('D_phys', 2):>6s}"
              f"  {f('v_rel', 2):>5s}  {f('theta_rel', 1):>5s}  {f('z_rel', 2):>5s}  {f('E', 2):>5s}"
              f"  {r['T_follow']:.2f} ({r['follow_set_by']})  {r['note']}")
    top = next((s["row"] for s in e1 if s["cap_pct"] == 100 and s["row"]), None)
    others = [s for s in e1 + e2 if top and s["row"] and s["row"] is not top]
    if others:
        print("\nAgainst the 100 % run (physics distance where replayed, else planned; effort E):")
        d0 = top.get("D_phys") or top["D_plan"]
        for s in others:
            r = s["row"]
            d = r.get("D_phys") or r["D_plan"]
            print(f"  {s['setting']:16s} {100 * d / d0:5.1f} % of the distance at {100 * r['E'] / top['E']:5.1f} % of the effort")
    print("\nChecks:")
    done1 = sorted((s for s in e1 if s["row"]), key=lambda s: s["cap_pct"])
    done2 = sorted((s for s in e2 if s["row"]), key=lambda s: s["target_m"])
    verdict = lambda done, bad: "not enough runs yet" if not done else "yes" if not bad else "NO (" + ", ".join(bad) + ")"
    falls = [f"{a['setting']} > {b['setting']}" for a, b in zip(done1, done1[1:]) if a["row"]["D_plan"] > b["row"]["D_plan"] + 0.01]
    print("  E1: the planned distance grows with the cap:", verdict(done1[1:], falls))
    dips = [f"{a['setting']} > {b['setting']}" for a, b in zip(done2, done2[1:]) if a["row"]["E"] > b["row"]["E"]]
    print("  E2: the effort grows with the target:", verdict(done2[1:], dips))
    missed = [s["setting"] for s in done2 if abs(s["row"]["D_plan"] - s["target_m"]) > s["tolerance_m"] + 1e-3]
    print("  E2: every plan lands on its target:", verdict(done2, missed))
    squeezed = [s["setting"] for s in done1 + done2 if s["row"]["follow_set_by"] == "bound"]
    print("  follow-through at a duration bound:", ", ".join(squeezed) if squeezed else "none")


def main():
    parser = argparse.ArgumentParser(description="Collect the experiment runs into docs/experiments/.")
    parser.add_argument("--configs", default=str(ROOT / "configs/trajopt/experiments"), help="the experiment configs")
    parser.add_argument("--out", default=str(ROOT / "docs/experiments"), help="where the csv and table files go")
    args = parser.parse_args()
    all_settings = settings(args.configs)
    for s in all_settings:
        s["row"] = pick(s["run"], farthest=s["target_m"] is None)
    e1 = [s for s in all_settings if s["target_m"] is None]
    e2 = [s for s in all_settings if s["target_m"] is not None]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = lambda group: [dict(s["row"], setting=s["setting"], cap_pct=s["cap_pct"], target_m=s["target_m"])
                          for s in group if s["row"]]
    write_csv(out / "e1.csv", sorted(rows(e1), key=lambda r: r["cap_pct"]))
    end = [r for r in rows(e1) if r["cap_pct"] == 100]                   # E2's curve ends at the max throw
    write_csv(out / "e2.csv", sorted(rows(e2), key=lambda r: r["target_m"]) + end)
    (out / "table.tex").write_text(table_tex(e1, e2))
    report(e1, e2)
    print(f"\nwrote e1.csv, e2.csv and table.tex in {out}")


if __name__ == "__main__":
    main()
