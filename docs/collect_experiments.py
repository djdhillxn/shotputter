"""Collect the paper's experiments into the files the paper and the slides read.

For every setting in configs/trajopt/experiments/ (E1: maximum distance with every body motor at 100,
80 and 60 % strength, robot.motor_strength, in the plan and in physics; E2: three target distances at
least effort) this reads the run in its
output.dir (each start's summary.json and config.yaml, and metrics.json once --play-candidates has
replayed it), picks the start to report and writes, in docs/experiments/:

    e1.csv     E1, one row per cap (60, 80, 100 %), every metric: the figure's dashed line
    e2.csv     E2, one row per target, then the 100 % run as the curve's end point: its solid line
    table.tex  the paper's Table tab:experiments as a whole tabular, for \\input in its table float

A setting not solved yet is left out of the CSVs and is a \\tbd row in the table, so the paper and
the slides build while the sweep is still running.

The start reported for a setting: of its starts that pass the optimizer's own test (largest
constraint violation below selection.max_violation, trusted between knots) and that, replayed in
physics, release on command near the planned time, never touch the shot again after release, never
hit themselves (no two of the robot's bodies press on each other harder than SELF_CONTACT_LIMIT_N:
metrics.json's self_contact), stand (never fall, and end still with only the soles on the floor:
metrics.json's stood), keep both feet inside the circle and land inside the sector, the one that
throws farthest in physics (E1) or has the least torque effort (E2), including its target-distance
checks. "valid" in the CSV counts those starts.
If none passes, a diagnostic start is reported with a note (and a dagger in the table). E2 misses
are excluded from the numerical results in the CSV and table; their run artifacts are preserved.
A start's plan is the solver's own unless that one failed in physics: then --play-candidates
(replay_start) put the best valid backup plan of the same solve in its place, plan_used in the CSV
names it and the table gives the setting a double dagger. The same pick among the solver's own plans
alone gives solver_valid, D_phys_solver and E_solver: what the backups changed.
Planned numbers come from summary.json (D_plan, and E = sum_k dt_k |tau_k / tau_max|^2), physics
numbers from metrics.json (D_phys and the release speed, elevation and height).

From shotputter/ (run_experiments.sh ends with it):
    python docs/collect_experiments.py
"""

import argparse
import csv
import json
import math
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.configuration import (clearance_feasibility_ok, contact_feasibility_ok, load_yaml, repo_path,
                               terminal_tilt_feasibility_ok)  # noqa: E402

SECTOR_HALF_ANGLE_DEG = 17.46        # World Athletics: the landing sector is 34.92 deg wide
RELEASE_TIME_TOLERANCE_S = 0.025     # separation time relative to the planned release
TARGET_PHYSICS_TOLERANCE_M = 0.20   # default for older configs without the field
SELF_CONTACT_LIMIT_N = 50.0          # the robot's bodies on each other: a hit above this, a graze below
COLUMNS = ("setting", "cap_pct", "target_m", "start", "starts", "valid", "plan_used", "solver_valid",
           "D_plan", "D_phys", "D_phys_solver", "v_rel", "theta_rel", "z_rel", "v_rel_plan", "theta_rel_plan",
           "z_rel_plan", "E", "E_solver", "t_rel", "T_turn", "T_strike", "T_follow", "follow_set_by",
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


def within_target(distance, target, tolerance):
    return distance is not None and math.isfinite(distance) and abs(distance - target) <= tolerance + 1e-9


def physics_problem(m, target=None, tolerance=TARGET_PHYSICS_TOLERANCE_M):
    """Why a replay does not count (None when it does)."""
    if m is None:
        return "not replayed"
    if m["error"]:
        return f"error: {m['error']}"
    if "stood" not in m:
        return "replayed before the standing and shot-touch checks: --play it again"
    if "self_contact" not in m:
        return "replayed before the self-contact check: --play it again"
    if m["self_contact"]["carry"]["peak_n"] > SELF_CONTACT_LIMIT_N:
        return "the robot hit itself while carrying the shot"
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
    if (not isinstance(landing.get("sector_angle_deg"), (int, float))
            or not math.isfinite(landing["sector_angle_deg"])):
        return "invalid landing measurement"
    if target is None and (not isinstance(landing.get("distance_past_rim_m"), (int, float))
                           or not math.isfinite(landing["distance_past_rim_m"])):
        return "invalid landing measurement"
    if m["fell"]:
        return "fell"
    if not m["stood"]:
        return ("ended with more than its soles on the floor" if m["end"]["floor_touched_by"]
                else "not still at the end")
    if m["self_contact"]["after_release"]["peak_n"] > SELF_CONTACT_LIMIT_N:
        return "the robot hit itself after release"
    if not m["feet_inside_circle"]:
        return "a foot outside the circle"
    if abs(landing["sector_angle_deg"]) > SECTOR_HALF_ANGLE_DEG:
        return "landed outside the sector"
    if target is not None and not within_target(landing.get("distance_past_rim_m"), target, tolerance):
        return "missed target in physics"
    return None


def start_row(folder):
    """One start: its row, whether it passes the optimizer's test, why physics does not count, its objective."""
    s = json.loads((folder / "summary.json").read_text())
    path = folder / "metrics.json"
    m = json.loads(path.read_text()) if path.exists() else None
    cfg = load_yaml(folder / "config.yaml")
    limit = cfg["selection"]["max_violation"]
    objective = cfg.get("objective", {})
    target = objective["target_distance_m"] if objective.get("kind") == "target_distance" else None
    plan_ok = (max(s["violations"].values()) < limit and s["between_knots"]["trusted"]
               and contact_feasibility_ok(cfg, s) and clearance_feasibility_ok(cfg, s)
               and terminal_tilt_feasibility_ok(cfg, s))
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
    selection = folder / "candidate_selection.json"
    if selection.exists():                   # the plan --play-candidates put in this start folder
        row["plan_used"] = json.loads(selection.read_text())["selected"]
    problem = physics_problem(m, target, objective.get("target_physics_tolerance_m", TARGET_PHYSICS_TOLERANCE_M))
    if not all(math.isfinite(row[key]) for key in ("D_plan", "E")):
        plan_ok = False
    if target is not None and not within_target(row["D_plan"], target, objective["target_tolerance_m"]):
        plan_ok = False
        problem = "missed target in plan"
    return row, plan_ok, problem, s["objective"]["total"]



# Keep the ordinary start directory as the public interface for the notebook, plots, and
# --view. The original nominal plan and every alternative stay in the candidate bank.
PLAN_FILES = ("plan.npz", "summary.json", "config.yaml", "cradle.json")
REPLAY_FILES = ("metrics.json", "rollout.npz")
VIDEO = "throw.mp4"                  # playback films each replay when it can (ffmpeg, a renderer)


def replay_start(folder, config=None, *, play_fn=None):
    """Replay every plan a start kept and promote one: the solver's own (candidate_00) whenever it
    passes, else the best valid backup of the same solve (E1: the farthest in physics, E2: the least
    planned effort), else candidate_00 again as the diagnostic choice (provided it replayed).

    The same start_row gate used for publication decides validity. All plans and outcomes are
    retained (candidate_selection.json). No figures are rendered during screening. Legacy
    single-plan runs still work. A new call replays all candidates; never reuse stale metrics
    from a different controller configuration.
    """
    if play_fn is None:
        from src.playback import play as play_fn
    folder = Path(folder)
    bank = folder / "candidates"
    if not bank.exists():
        return play_fn(folder, config=config, pictures=False)
    manifest = json.loads((bank / "manifest.json").read_text())
    entries = manifest["candidates"]
    ids = [entry["id"] for entry in entries]
    if not ids or ids != [f"candidate_{i:02d}" for i in range(len(ids))]:
        raise ValueError(f"Invalid candidate manifest in {bank}")
    root_config = load_yaml(folder / "config.yaml")
    if config is None:
        # All candidates must use the same playback settings, including on a repeat
        # after a previous replay with an override.
        config = root_config.get("playback")
    objective = load_yaml(bank / ids[0] / "config.yaml").get("objective", {})
    farthest = objective.get("kind") != "target_distance"
    report_path = folder / "candidate_selection.json"
    report_path.unlink(missing_ok=True)
    # Invalidate the public replay before a new selection. If every replay raises or
    # the process is interrupted, a previous winner must not masquerade as this run.
    for filename in REPLAY_FILES + (VIDEO,):
        (folder / filename).unlink(missing_ok=True)
    outcomes, replayed, valid = [], [], []
    for entry in entries:
        candidate = bank / entry["id"]
        outcome = dict(entry, valid=False)
        outcomes.append(outcome)
        for filename in REPLAY_FILES + (VIDEO,):
            (candidate / filename).unlink(missing_ok=True)
        # Report the same numerical gate even if the simulator raises an exception.
        try:
            row, ok, _, _ = start_row(candidate)
            outcome.update(plan_ok=bool(ok), D_plan=row["D_plan"], E=row["E"])
            play_fn(candidate, config=config, pictures=False)
            if not all((candidate / name).is_file() for name in REPLAY_FILES):
                raise RuntimeError("playback did not save both replay artifacts")
            row, ok, problem, _ = start_row(candidate)
            eligible = bool(ok and problem is None and math.isfinite(row["E"])
                            and row.get("D_phys") is not None and math.isfinite(row["D_phys"]))
            outcome.update(plan_ok=bool(ok), physics_problem=problem, valid=eligible,
                           D_phys=row.get("D_phys"), stood=row.get("stood"), fell=row.get("fell"))
            if ok and problem is None and not eligible:
                outcome["physics_problem"] = "non-finite selection metric"
            replayed.append((candidate, row))
            if eligible:
                valid.append((candidate, row))
        except Exception as exc:
            for filename in REPLAY_FILES + (VIDEO,):
                (candidate / filename).unlink(missing_ok=True)
            outcome.update(physics_problem=f"replay error: {exc}", replay_error=str(exc))
        print(f"{entry['id']}: valid={outcome['valid']} | D_phys={outcome.get('D_phys')} | "
              f"E={outcome.get('E')} | {outcome.get('physics_problem') or 'passed'}", flush=True)
    if outcomes[0]["valid"]:                 # the solver's own plan stands whenever it passes
        selected = bank / ids[0]
    elif valid:
        selected = max(valid, key=lambda item: item[1]["D_phys"] if farthest else -item[1]["E"])[0]
    else:
        selected = replayed[0][0] if replayed else None
    report = {"requested": manifest["requested"], "retained": len(entries), "replayed": len(replayed),
              "valid_candidates": len(valid), "nominal_valid": outcomes[0]["valid"],
              "selected": selected.name if selected is not None else None,
              "valid": bool(valid), "candidates": outcomes}
    if selected is not None:
        for filename in PLAN_FILES + ("rollout.npz", "metrics.json") + ((VIDEO,) if (selected / VIDEO).exists() else ()):
            target = folder / filename
            tmp = target.with_name(target.name + ".tmp")
            shutil.copy2(selected / filename, tmp)
            tmp.replace(target)
        # These images, if present, describe a prior plan; --play can regenerate them.
        for filename in ("filmstrip.png", "plan_filmstrip.png", "throw.gif"):
            (folder / filename).unlink(missing_ok=True)
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(report_path)
    if selected is None:
        raise RuntimeError(f"No candidate completed replay; see {report_path}")
    print(f"Selected {selected.name}: {len(valid)}/{len(entries)} valid candidates", flush=True)
    return json.loads((folder / "metrics.json").read_text())

def solver_plan(start):
    """A start's own solver plan: candidate_00 of its bank once --play-candidates has replayed the start
    (it may have put a backup in the start folder), else the start folder itself."""
    nominal = start / "candidates" / "candidate_00"
    return nominal if (start / "candidate_selection.json").exists() and (nominal / "summary.json").exists() else start


def pick(run, farthest=True):
    """The start to report for a run folder (None before it is solved), with starts, valid and note.
    Of the valid starts (they pass the optimizer's test and the physics checks), the one that throws
    farthest in physics; with farthest False (a target distance), the one with the least torque effort.
    If none is valid, a diagnostic start: the farthest plan (or the least effort) of the
    starts that pass the optimizer's test. solver_valid, D_phys_solver and E_solver: how many of the
    starts' own solver plans are valid and the same pick among those alone (None if none is): the
    result without the backups."""
    folders = [d for d in sorted(Path(run).glob("start_*")) if (d / "summary.json").exists()]
    starts = [start_row(d) for d in folders]
    if not starts:
        return None
    valid = [st for st in starts if st[1] and st[2] is None]
    pool = valid or [st for st in starts if st[1]] or starts
    distance = "D_phys" if valid else "D_plan"
    row, plan_ok, problem, _ = (max(pool, key=lambda st: st[0][distance]) if farthest
                                else min(pool, key=lambda st: st[0]["E"]))
    note = "" if valid else (problem if plan_ok or problem == "missed target in plan"
                             else "no start passes the optimizer's test")
    solver = [r for r, ok, why, _ in map(start_row, map(solver_plan, folders)) if ok and why is None]
    best = (max(solver, key=lambda r: r["D_phys"]) if farthest else min(solver, key=lambda r: r["E"])) if solver else {}
    return dict(row, starts=len(starts), valid=len(valid), note=note, solver_valid=len(solver),
                D_phys_solver=best.get("D_phys"), E_solver=best.get("E"))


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
    def line(label, row, target=False):
        if target and row is not None and not row["valid"]:
            return f"{label}$^\\dagger$ & " + " & ".join(["--"] * 6) + r" \\"
        if row is None:
            return f"{label} & " + " & ".join([r"\tbd{--}"] * 6) + r" \\"
        cells = [(row["D_plan"], 2), (row.get("D_phys"), 2), (row.get("v_rel"), 2), (row.get("theta_rel"), 1),
                 (row.get("z_rel"), 2), (row["E"], 2)]
        mark = (r"$^\dagger$" if not row["valid"]
                else r"$^\ddagger$" if row.get("plan_used") not in (None, "candidate_00") else "")
        return f"{label}{mark} & " + " & ".join("--" if v is None else f"${v:.{p}f}$" for v, p in cells) + r" \\"
    lines = ["% WRITTEN BY docs/collect_experiments.py from the runs of configs/trajopt/experiments/: run it",
             "% again (python docs/collect_experiments.py), do not edit. A dagger marks a setting none of whose",
             "% starts passed the physics checks (its csv row says why); \\tbd{--} a setting not solved",
             "% yet; -- one not replayed yet. A double dagger marks a setting whose throw comes from a backup",
             "% plan of its solve (the solver's own plan failed in physics; the csv's plan_used names it).",
             TABLE_HEAD]
    lines.append(r"\multicolumn{7}{@{}l}{\emph{Maximum distance at a torque cap}} \\")
    lines += [line(rf"${s['cap_pct']}\%$", s["row"]) for s in sorted(e1, key=lambda s: -s["cap_pct"])]
    lines += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Least effort for a target distance}} \\"]
    lines += [line(rf"$D^*{{=}}{s['target_m']:g}$\,m", s["row"], target=True) for s in sorted(e2, key=lambda s: -s["target_m"])]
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
    print("\nThe solver's own plans alone (without the backups of --play-candidates):")
    for s in e1 + e2:
        r = s["row"]
        if r is None:
            continue
        best = ("--" if not r["solver_valid"] else f"D_phys {r['D_phys_solver']:.2f} m" if s["target_m"] is None
                else f"E {r['E_solver']:.2f} s")
        used = f"; the reported throw is backup {r['plan_used']}" if r.get("plan_used") not in (None, "candidate_00") else ""
        print(f"  {s['setting']:16s} {r['solver_valid']}/{r['starts']} valid, best {best}{used}")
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
    done2 = sorted((s for s in e2 if s["row"] and s["row"]["valid"]), key=lambda s: s["target_m"])
    print(f"  E2: {len(done2)}/{len(e2)} targets validated")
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
    end = [r for r in rows(e1) if r["cap_pct"] == 100 and r["valid"]]                   # E2's curve ends at the max throw
    write_csv(out / "e2.csv", sorted((r for r in rows(e2) if r["valid"]), key=lambda r: r["target_m"]) + end)
    (out / "table.tex").write_text(table_tex(e1, e2))
    report(e1, e2)
    print(f"\nwrote e1.csv, e2.csv and table.tex in {out}")


if __name__ == "__main__":
    main()
