import json
import shutil
from pathlib import Path
import tempfile
import unittest

from docs.collect_experiments import physics_problem, pick, start_row, replay_start, table_tex


def metrics(reason="commanded_release", actual=1.005, distance=4.0, carry_n=0.0, after_n=0.0):
    hit = lambda force: {"peak_n": force, "bodies": ["torso_link", "left_shoulder_roll_link"] if force else None,
                         "time_after_start_s": 0.5 if force else None}
    return {
        "error": None, "release_reason": reason, "fell": False, "stood": True, "feet_inside_circle": True,
        "feet_max_radius_m": 1.0, "shot_touched_robot_after_release": False,
        "self_contact": {"carry": hit(carry_n), "after_release": hit(after_n)},
        "end": {"window_s": 0.5, "max_com_speed_m_s": 0.0001, "floor_touched_by": [], "still": True},
        "release": {"planned_time_s": 1.0, "time_after_start_s": actual,
                    "speed_m_s": 5.0, "elevation_deg": 20.0, "pos_m": [0.0, 0.0, 1.8]},
        "landing": {"measured": True, "sector_angle_deg": 0.0, "distance_past_rim_m": distance},
    }


def run_folder(folder, starts):
    """A run folder with one start per (planned distance, objective, its metrics.json)."""
    phase = {"duration_s": 0.5, "set_by": "objective"}
    for i, (planned, objective, replay) in enumerate(starts):
        path = Path(folder) / f"start_{i:02d}"
        path.mkdir()
        summary = {"landing": {"distance_past_rim_m": planned}, "release": metrics()["release"],
                   "timing": {"release_s": 1.0, "turn": phase, "strike": phase, "follow": phase},
                   "violations": {"dynamics": 0.0}, "between_knots": {"trusted": True},
                   "torque_integral_s": 1.0, "objective": {"total": objective}}
        (path / "summary.json").write_text(json.dumps(summary))
        (path / "metrics.json").write_text(json.dumps(replay))
        (path / "config.yaml").write_text("selection: {max_violation: 0.01}\n")
    return Path(folder)


class ExperimentCollectorTests(unittest.TestCase):
    def _portfolio(self, folder, target=None):
        run = run_folder(folder, [(4.0, -4.0, metrics()), (4.0, -4.0, metrics()), (4.0, -4.0, metrics())])
        start = run / "start_00"
        bank = start / "candidates"
        bank.mkdir()
        for i, effort in enumerate((1., 2., 0.5)):
            original = run / f"start_{i:02d}"
            cand = bank / f"candidate_{i:02d}"
            cand.mkdir()
            for name in ("summary.json", "config.yaml"):
                shutil.copy2(original / name, cand / name)
            (cand / "plan.npz").write_bytes(bytes([i]))
            (cand / "cradle.json").write_text(str(i))
            summary = json.loads((cand / "summary.json").read_text())
            summary["torque_integral_s"] = effort
            (cand / "summary.json").write_text(json.dumps(summary))
            if target is not None:
                with (cand / "config.yaml").open("a") as f:
                    f.write("objective: {kind: target_distance, target_distance_m: 4.0, "
                            "target_tolerance_m: 0.01, target_physics_tolerance_m: 0.20}\n")
        (bank / "manifest.json").write_text(json.dumps({"requested": 6, "candidates": [
            {"id": f"candidate_{i:02d}", "iteration": i, "reason": "test"} for i in range(3)]}))
        return start

    def test_portfolio_replays_all_and_promotes_valid_physical_winner(self):
        with tempfile.TemporaryDirectory() as folder:
            start = self._portfolio(folder)
            seen = []
            def play(candidate, config=None, pictures=True):
                self.assertFalse(pictures)
                i = int(candidate.name[-2:]); seen.append(i)
                m = metrics(distance=(4.7, 4.5, 4.2)[i])
                if i == 0: m.update(fell=True, stood=False)
                (candidate / "metrics.json").write_text(json.dumps(m))
                (candidate / "rollout.npz").write_bytes(bytes([i]))
                (candidate / "throw.mp4").write_bytes(bytes([i]))
            replay_start(start, play_fn=play)
            self.assertEqual(seen, [0, 1, 2])
            self.assertEqual(start_row(start)[0]["D_phys"], 4.5)
            self.assertEqual((start / "plan.npz").read_bytes(), b"\x01")
            self.assertEqual((start / "rollout.npz").read_bytes(), b"\x01")
            self.assertEqual((start / "throw.mp4").read_bytes(), b"\x01")     # the selected plan's film
            self.assertEqual((start / "candidates/candidate_00/plan.npz").read_bytes(), b"\x00")
            report = json.loads((start / "candidate_selection.json").read_text())
            self.assertEqual((report["selected"], report["valid_candidates"], report["nominal_valid"]),
                             ("candidate_01", 2, False))

    def test_portfolio_keeps_a_valid_solver_plan(self):
        """The solver's own plan (candidate_00) stands whenever it passes, even if a backup throws
        farther (E1) or takes less effort (E2): a backup only replaces a solver plan that fails."""
        for target, distances in ((None, (4.0, 4.5, 4.2)), (4.0, (4.0, 4.1, 3.9))):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as folder:
                start = self._portfolio(folder, target)           # efforts 1, 2 and 0.5
                def play(candidate, config=None, pictures=True):
                    i = int(candidate.name[-2:])
                    (candidate / "metrics.json").write_text(json.dumps(metrics(distance=distances[i])))
                    (candidate / "rollout.npz").write_bytes(bytes([i]))
                replay_start(start, play_fn=play)
                report = json.loads((start / "candidate_selection.json").read_text())
                self.assertEqual((report["selected"], report["valid_candidates"], report["nominal_valid"]),
                                 ("candidate_00", 3, True))
                self.assertEqual((start / "plan.npz").read_bytes(), b"\x00")

    def test_portfolio_rejects_terminal_tilt_violation(self):
        with tempfile.TemporaryDirectory() as folder:
            start = self._portfolio(folder)
            for i, angle in enumerate((16., 15., 14.)):
                c = start / "candidates" / f"candidate_{i:02d}"
                with (c / "config.yaml").open("a") as f:
                    f.write("finish: {max_pelvis_tilt_deg: 15, max_trunk_tilt_deg: 20}\n")
                summary = json.loads((c / "summary.json").read_text())
                summary["end"] = {"pelvis_tilt_deg":angle,"trunk_tilt_deg":20.}
                (c / "summary.json").write_text(json.dumps(summary))
            def play(candidate, config=None, pictures=True):
                i = int(candidate.name[-2:])
                (candidate / "metrics.json").write_text(json.dumps(metrics(distance=(6.,5.,4.)[i])))
                (candidate / "rollout.npz").write_bytes(bytes([i]))
            replay_start(start, play_fn=play)
            report = json.loads((start / "candidate_selection.json").read_text())
            self.assertEqual(report["selected"], "candidate_01")
            self.assertEqual(report["valid_candidates"], 2)

    def test_portfolio_target_effort_and_physics_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            start = self._portfolio(folder, target=4.0)
            def play(candidate, config=None, pictures=True):
                i = int(candidate.name[-2:])
                m = metrics(distance=(4.0, 4.1, 4.3)[i])
                (candidate / "metrics.json").write_text(json.dumps(m))
                (candidate / "rollout.npz").write_bytes(bytes([i]))
            replay_start(start, play_fn=play)
            report = json.loads((start / "candidate_selection.json").read_text())
            self.assertEqual(report["selected"], "candidate_00")  # cheapest candidate missed target
            self.assertEqual(report["valid_candidates"], 2)
            self.assertEqual(report["candidates"][2]["physics_problem"], "missed target in physics")

    def test_portfolio_preserves_diagnostic_and_rejects_stale_replays(self):
        with tempfile.TemporaryDirectory() as folder:
            start = self._portfolio(folder)
            def play(candidate, config=None, pictures=True):
                i = int(candidate.name[-2:])
                if i == 1: raise RuntimeError("simulator error")
                (candidate / "metrics.json").write_text(json.dumps(dict(metrics(), fell=True, stood=False)))
                (candidate / "rollout.npz").write_bytes(bytes([i]))
            stale = start / "candidates/candidate_01/metrics.json"
            stale.write_text(json.dumps(metrics(distance=99.0)))
            replay_start(start, play_fn=play)
            self.assertFalse(stale.exists())
            report = json.loads((start / "candidate_selection.json").read_text())
            self.assertEqual((report["selected"], report["valid_candidates"], report["replayed"]),
                             ("candidate_00", 0, 2))
            self.assertEqual(start_row(start)[2], "fell")
            self.assertIn("simulator error", report["candidates"][1]["replay_error"])
            def failed(*args, **kwargs): raise RuntimeError("all failed")
            with self.assertRaisesRegex(RuntimeError, "No candidate completed replay"):
                replay_start(start, play_fn=failed)
            self.assertIsNone(json.loads((start / "candidate_selection.json").read_text())["selected"])
            self.assertFalse((start / "metrics.json").exists())
            self.assertEqual(start_row(start)[2], "not replayed")

    def test_portfolio_uses_lowest_effort_among_valid_target_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            start = self._portfolio(folder, target=4.0)
            # The solver's plan misses the target in physics; raw effort ranks the backups even
            # when the final regularized objective would favor the other one.
            for i, total in enumerate((1.1, 2.1, 3.0)):
                path = start / "candidates" / f"candidate_{i:02d}" / "summary.json"
                summary = json.loads(path.read_text())
                summary["objective"]["total"] = total
                path.write_text(json.dumps(summary))
            def play(candidate, config=None, pictures=True):
                i = int(candidate.name[-2:])
                (candidate / "metrics.json").write_text(json.dumps(metrics(distance=(4.3, 4.15, 3.95)[i])))
                (candidate / "rollout.npz").write_bytes(bytes([i]))
            replay_start(start, play_fn=play)
            report = json.loads((start / "candidate_selection.json").read_text())
            self.assertEqual((report["selected"], report["valid_candidates"], report["nominal_valid"]),
                             ("candidate_02", 2, False))
            self.assertEqual(start_row(start)[0]["E"], 0.5)

    def test_portfolio_never_promotes_contact_invalid_alternative(self):
        with tempfile.TemporaryDirectory() as folder:
            start = self._portfolio(folder)
            bad = start / "candidates/candidate_02"
            with (bad / "config.yaml").open("a") as f:
                f.write("solver: {contact_scaling: {slip: 1.0e5}}\n")
            def play(candidate, config=None, pictures=True):
                i = int(candidate.name[-2:])
                # the solver's plan falls: the choice is among the backups
                (candidate / "metrics.json").write_text(json.dumps(dict(metrics(distance=(4.0, 4.5, 5.0)[i]),
                                                                        fell=i == 0, stood=i > 0)))
                (candidate / "rollout.npz").write_bytes(bytes([i]))
            replay_start(start, play_fn=play)
            report = json.loads((start / "candidate_selection.json").read_text())
            self.assertEqual(report["selected"], "candidate_01")
            self.assertFalse(report["candidates"][2]["plan_ok"])

    def test_portfolio_never_promotes_friction_or_lift_invalid_alternative(self):
        for bad in ("friction", "lift"):
            with self.subTest(group=bad), tempfile.TemporaryDirectory() as folder:
                start = self._portfolio(folder)
                for i in range(3):
                    candidate = start / f"candidates/candidate_{i:02d}"
                    with (candidate / "config.yaml").open("a") as f:
                        f.write("solver: {contact_scaling: {friction: 100}}\n"
                                "feet: {slip_reference_step_s: 0.02}\n")
                    path = candidate / "summary.json"
                    summary = json.loads(path.read_text())
                    summary["contact_feasibility"] = {"valid": True,
                                                       "friction": {"valid": True},
                                                       "lift": {"valid": True}}
                    if i == 2:
                        summary["contact_feasibility"][bad]["valid"] = False
                    path.write_text(json.dumps(summary))
                def play(candidate, config=None, pictures=True):
                    i = int(candidate.name[-2:])
                    (candidate / "metrics.json").write_text(json.dumps(dict(metrics(distance=4.+i),
                                                                            fell=i == 0, stood=i > 0)))
                    (candidate / "rollout.npz").write_bytes(bytes([i]))
                replay_start(start, play_fn=play)
                report = json.loads((start / "candidate_selection.json").read_text())
                self.assertEqual(report["selected"], "candidate_01")
                self.assertFalse(report["candidates"][2]["plan_ok"])

    def test_portfolio_never_promotes_clearance_invalid_alternative(self):
        with tempfile.TemporaryDirectory() as folder:
            start = self._portfolio(folder)
            for i in range(3):
                candidate = start / "candidates" / f"candidate_{i:02d}"
                with (candidate / "config.yaml").open("a") as f:
                    f.write("clearance: {max_violation_m: 0.0001}\n")
                path = candidate / "summary.json"
                summary = json.loads(path.read_text())
                summary["clearance_feasibility"] = {"max_excess_m": (0., .00005, .0002)[i]}
                path.write_text(json.dumps(summary))
            def play(candidate, config=None, pictures=True):
                i = int(candidate.name[-2:])
                (candidate / "metrics.json").write_text(json.dumps(dict(metrics(distance=(4., 4.5, 5.)[i]),
                                                                        fell=i == 0, stood=i > 0)))
                (candidate / "rollout.npz").write_bytes(bytes([i]))
            replay_start(start, play_fn=play)
            report = json.loads((start / "candidate_selection.json").read_text())
            self.assertEqual(report["selected"], "candidate_01")
            self.assertFalse(report["candidates"][2]["plan_ok"])

    def test_backups_are_marked_and_the_solver_plans_reported_alone(self):
        """pick names the plan the reported start used (plan_used) and makes the same pick among the
        starts' own solver plans alone; the table marks a throw from a backup with a double dagger."""
        with tempfile.TemporaryDirectory() as folder:
            start = self._portfolio(folder)                       # start_00 has a bank, the others none
            def play(candidate, config=None, pictures=True):
                i = int(candidate.name[-2:])
                (candidate / "metrics.json").write_text(json.dumps(dict(metrics(distance=(4.7, 4.5, 4.2)[i]),
                                                                        fell=i == 0, stood=i > 0)))
                (candidate / "rollout.npz").write_bytes(bytes([i]))
            replay_start(start, play_fn=play)
            row = pick(start.parent)
            self.assertEqual((row["start"], row["plan_used"], row["valid"], row["D_phys"]), (0, "candidate_01", 3, 4.5))
            self.assertEqual((row["solver_valid"], row["D_phys_solver"]), (2, 4.0))
            self.assertIn(r"$100\%$$^\ddagger$ &", table_tex([{"cap_pct": 100, "row": row}], []))

    def test_portfolio_legacy_run_replays_once(self):
        with tempfile.TemporaryDirectory() as folder:
            start = run_folder(folder, [(4.0, -4.0, metrics())]) / "start_00"
            calls = []
            def play(candidate, config=None, pictures=True):
                calls.append((candidate, pictures))
                return metrics()
            self.assertEqual(replay_start(start, play_fn=play), metrics())
            self.assertEqual(calls, [(start, False)])

    def test_scaled_contact_gate_requires_valid_report(self):
        with tempfile.TemporaryDirectory() as folder:
            run = run_folder(folder, [(4.0, -4.0, metrics()), (3.9, -3.9, metrics(distance=3.9))])
            first = run / "start_00"
            second = run / "start_01"
            config = "selection: {max_violation: 0.01}\nsolver: {contact_scaling: {slip: 1.0e5}}\n"
            for start in (first, second):
                (start / "config.yaml").write_text(config)
            def report(start, valid):
                path = start / "summary.json"
                summary = json.loads(path.read_text())
                summary["violations"]["feet slip"] = 7.9e-7 if not valid else 0.0
                summary["contact_feasibility"] = {"valid": valid}
                path.write_text(json.dumps(summary))
            self.assertEqual(start_row(first)[1:3], (False, None))  # missing report fails closed
            report(first, False)
            report(second, True)
            self.assertEqual(start_row(first)[1:3], (False, None))  # physics still passed
            self.assertEqual(start_row(second)[1:3], (True, None))
            row = pick(run)
            self.assertEqual((row["start"], row["valid"]), (1, 1))
            # Unit scaling and historical snapshots preserve their old selection semantics.
            for legacy in ("", "solver: {contact_scaling: {slip: 1.0}}\n"):
                (first / "config.yaml").write_text("selection: {max_violation: 0.01}\n" + legacy)
                self.assertEqual(start_row(first)[1:3], (True, None))

    def test_release_requires_a_command_and_a_time_inside_the_window(self):
        for actual in (0.975, 1.005, 1.025):
            self.assertIsNone(physics_problem(metrics(actual=actual)))
        self.assertEqual(physics_problem(metrics("grip_loss")), "grip loss")
        self.assertEqual(physics_problem(metrics(None)), "release was not commanded")
        for actual in (0.9749, 1.0251):
            self.assertEqual(physics_problem(metrics(actual=actual)), "released outside the timing window")
        for actual in (None, float("nan")):
            self.assertEqual(physics_problem(metrics(actual=actual)), "release timing unavailable")
        self.assertEqual(physics_problem(dict(metrics(), release=None)), "shot not released")

    def test_a_start_counts_only_if_the_robot_stood_and_the_shot_flew_free(self):
        """metrics.json's stood (it never fell, and ended still on its soles alone) and its touch of the
        shot after release; a replay made before those checks has to be played again."""
        self.assertEqual(physics_problem(dict(metrics(), shot_touched_robot_after_release=True)),
                         "the shot touched the robot after release")
        lying = dict(metrics(), stood=False, end=dict(metrics()["end"], floor_touched_by=["torso_link"], still=False))
        self.assertEqual(physics_problem(lying), "ended with more than its soles on the floor")
        self.assertEqual(physics_problem(dict(lying, fell=True)), "fell")
        moving = dict(metrics(), stood=False, end=dict(metrics()["end"], max_com_speed_m_s=0.2, still=False))
        self.assertEqual(physics_problem(moving), "not still at the end")
        old = metrics()
        del old["stood"]
        self.assertIn("--play it again", physics_problem(old))

    def test_a_start_counts_only_if_the_robot_never_hit_itself(self):
        """metrics.json's self_contact: two of the robot's bodies pressing on each other harder than
        SELF_CONTACT_LIMIT_N, while it carries the shot (before the release checks: such a hit is what
        loses the grip) or after release (after the fall checks); a graze does not count, and a
        replay made before the check has to be played again."""
        self.assertIsNone(physics_problem(metrics(carry_n=50.0, after_n=50.0)))
        self.assertEqual(physics_problem(metrics("grip_loss", carry_n=50.1)), "the robot hit itself while carrying the shot")
        self.assertEqual(physics_problem(metrics(after_n=50.1)), "the robot hit itself after release")
        self.assertEqual(physics_problem(dict(metrics(after_n=300.0), fell=True)), "fell")
        old = metrics()
        del old["self_contact"]
        self.assertEqual(physics_problem(old), "replayed before the self-contact check: --play it again")

    def test_the_farthest_valid_physical_throw_is_reported(self):
        """E1: of the valid starts, the one that throws farthest in physics (not the farthest plan, not
        the lowest objective); E2 (farthest=False): the least effort. With none valid, best.json's
        start (the farthest plan), with the reason it does not count."""
        with tempfile.TemporaryDirectory() as folder:
            run = run_folder(folder, [(5.0, -5.0, metrics("grip_loss", distance=5.0)),
                                      (4.0, -4.0, metrics(distance=3.6)),
                                      (3.9, -3.9, metrics(distance=3.8))])
            row = pick(run)
            self.assertEqual((row["start"], row["valid"], row["D_phys"], row["stood"]), (2, 2, 3.8, 1))
            self.assertEqual(pick(run, farthest=False)["start"], 1)
            for i in (1, 2):
                (run / f"start_{i:02d}" / "metrics.json").unlink()
            row = pick(run)
            self.assertEqual((row["start"], row["valid"], row["note"]), (0, 0, "grip loss"))

    def test_target_requires_both_distances_and_ranks_by_effort(self):
        with tempfile.TemporaryDirectory() as folder:
            run = run_folder(folder, [(4.0, 0.1, metrics(distance=4.0)),
                                      (4.05, 2.0, metrics(distance=3.8)),
                                      (4.0, 0.0, metrics(distance=4.201)),
                                      (3.94, 0.0, metrics(distance=4.0))])
            for i, effort in enumerate((2.0, 1.0, 0.1, 0.1)):
                path = run / f"start_{i:02d}"
                summary = json.loads((path / "summary.json").read_text())
                summary["torque_integral_s"] = effort
                (path / "summary.json").write_text(json.dumps(summary))
                (path / "config.yaml").write_text(
                    "selection: {max_violation: 0.01}\n"
                    "objective: {kind: target_distance, target_distance_m: 4.0, "
                    "target_tolerance_m: 0.05, target_physics_tolerance_m: 0.20}\n")
            row = pick(run, farthest=False)
            self.assertEqual((row["start"], row["valid"], row["E"]), (1, 2, 1.0))
            self.assertEqual(start_row(run / "start_02")[1:3], (True, "missed target in physics"))
            self.assertEqual(start_row(run / "start_03")[1:3], (False, "missed target in plan"))
            self.assertIsNone(physics_problem(metrics(distance=4.201)))  # E1 unchanged
            self.assertIsNone(physics_problem(metrics(distance=4.2), 4.0))
            self.assertEqual(physics_problem(metrics(distance=float("nan")), 4.0), "missed target in physics")
