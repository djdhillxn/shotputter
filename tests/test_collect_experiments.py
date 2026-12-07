import json
from pathlib import Path
import tempfile
import unittest

from docs.collect_experiments import physics_problem, pick


def metrics(reason="commanded_release", actual=1.005):
    return {
        "error": None, "release_reason": reason, "fell": False, "feet_inside_circle": True,
        "feet_max_radius_m": 1.0,
        "release": {"planned_time_s": 1.0, "time_after_start_s": actual,
                    "speed_m_s": 5.0, "elevation_deg": 20.0, "pos_m": [0.0, 0.0, 1.8]},
        "landing": {"measured": True, "sector_angle_deg": 0.0, "distance_past_rim_m": 4.0},
    }


class ExperimentCollectorTests(unittest.TestCase):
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

    def test_collector_skips_a_higher_scoring_grip_loss(self):
        phase = {"duration_s": 0.5, "set_by": "objective"}
        summary = {"landing": {"distance_past_rim_m": 4.0}, "release": metrics()["release"],
                   "timing": {"release_s": 1.0, "turn": phase, "strike": phase, "follow": phase},
                   "violations": {"dynamics": 0.0}, "between_knots": {"trusted": True},
                   "torque_integral_s": 1.0}
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            for start, replay, score in ((0, metrics("grip_loss"), -5.0), (1, metrics(), -4.0)):
                path = run / f"start_{start:02d}"
                path.mkdir()
                (path / "summary.json").write_text(json.dumps(dict(summary, objective={"total": score})))
                (path / "metrics.json").write_text(json.dumps(replay))
                (path / "config.yaml").write_text("selection: {max_violation: 0.01}\n")
            row = pick(run)
            self.assertEqual((row["start"], row["valid"]), (1, 1))
            (run / "start_01" / "metrics.json").unlink()
            self.assertEqual((pick(run)["valid"], pick(run)["note"]), (0, "grip loss"))
