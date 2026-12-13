# E0: the right arm alone puts the shot

E0 is a reduced experiment run before E1 (maximum distance) and E2 (minimum effort at a target
distance). The robot cannot fall or step. Its pelvis is welded to the world, and its legs, torso
and left arm are held by equality constraints. Only the seven right-arm motors and the twelve
right-finger motors act. Everything else is as in E1/E2:

- the H1-2 model, the arena and the 4 kg / 110 mm free shot;
- the contact model, the motor torque limits and the URDF joint speeds;
- release detection and the landing rule.

The fixture is external support, so an E0 throw is not a legal or balanced put. Code:
`src/traj_gen.py`. Settings: `configs/trajgen/arm_only.yaml`. Tests: `tests/test_traj_gen.py`.

## Run

From the repository root, in the `shotputter` environment:

```sh
python -m src.traj_gen                                    # 15, 35 and 55 deg, ~12 s in all
python -m src.traj_gen --angle 35 --out docs/runs/e0_35   # one angle
python -m src.traj_gen --preflight-only --out docs/runs/e0_check
python -m src.traj_gen --pictures --out docs/runs/e0_pictures
mjpython -m src.traj_gen --view docs/runs/e0_arm_only/angle_35deg
python -m unittest tests.test_traj_gen
```

`--out` must be a new folder. The default is `output_dir` in the YAML. To try a variant, write a
YAML that begins `extends: arm_only.yaml` and states only what differs. It can also add a new
angle under `angles:`, giving all seven of that angle's keys. Every run writes the settings it
used to `config.yaml`, and passing that file to `--config` repeats the run bit for bit. Runs are
deterministic, on CPU, with no IPOPT solve. The exit code is 2 when a throw is invalid.

## Method

For each commanded launch elevation (the sector is along +x):

1. **Grasp.** The keyframe `configs/waypoints/arm_only_start.json` is upright, faces +x and
   cradles the shot by the right shoulder. It is held still for `settle_s` = 0.6 s with the
   fixture on. That physical state (positions, velocities and contacts) starts every angle.
2. **Path.** The cradle centre (the shot's centre in the hand) follows a path coordinate s:
   - From 0 to `stroke_m` = 0.54 m the path ends at the release point, where it leaves along the
     launch direction d.
   - After release the path runs on for `follow_through_m`. Meanwhile the hand gives back 75 % of
     that distance along d, drops 4.5 cm and moves 1 cm to the robot's right, so it gets out of
     the shot's way.
   - The palm's support axis tilts forward along the stroke (`palm_tilt_deg`, a pulse and an
     optional terminal tilt). The twist about that axis is free.
   - Position, tangent and curvature are continuous at every join.
3. **IK.** Bounded damped least squares, solved every 2.5 mm of path and seeded by the previous
   solution, gives the arm joints. A C2 cubic B-spline q(s) with knots every 12 mm is fitted
   through them.
4. **Timing.** A linear program in ξ(s) = ṡ² (a cubic B-spline) maximizes the release speed. Its
   limits:
   - 98 % of each joint's URDF speed;
   - a path speed of 1.3 m/s over the first 35 % of the stroke, opening to 3.5 m/s by 70 %;
   - |s̈| at most `max_delivery_accel_m_s2` (8 m/s², 6 m/s² at 35°);
   - |ds̈/ds| at most 250 s⁻²;
   - ξ(0) = 0 and s̈ = 0 at release.

   The follow-through brakes the release speed v to rest with the cubic law
   v (1 − 3w² + 2w³) over 2 `follow_through_m` / v.
5. **Preflight.** The spline is checked on its knots and midpoints, and the joint speeds at every
   0.5 ms physics step:
   - each joint stays within its limits, kept 0.001 rad inside them;
   - the IK error stays within 2 mm and 3°;
   - no collision gap of the stance model closes below 1 mm;
   - no joint exceeds its URDF speed.

   If any angle fails, nothing is thrown.
6. **Throw.** Each arm motor gets M q̈_ref + bias − passive at the actual state, plus PD at twice
   the playback gains. Until the planned release it also gets the shot's weight and inertia,
   J^T m (a_ref − g) at the cradle centre. This shot term exists only in the motor command; no
   force acts on the free shot. `WholeBodyShotPutController.apply_torques` clips each command to
   its motor limit and steps the contact physics. The fingers start opening 60 ms before the
   planned release and take 60 ms. Once the shot has left, the thumb moves clear over 60 ms.
   The release is the moment the shot physically separates from the hand.

## The per-angle path shapes

The shared settings above are common to all angles. Each angle's **delivery shape** is set on its
own in `angles:` and was tuned for that angle alone. It is the best valid result of a sequence of
single-angle sweeps (December 2026: release geometry, terminal line, release schedule, then
follow-through). In the last sweep (32 trials, 17 valid), the existing shape was best at 15° and
35°, and a terminal palm tilt of 0° was best at 55°. The shapes are therefore not one common
law, and the paper should say so.

| Angle | Release point from start (fwd, up) | Shape | Palm tilt | Pulse | Terminal tilt | Max s̈ |
|---|---|---|---|---|---|---|
| 15° | 0.50, 0.18 m | Hermite curve | 10° | 12° | none | 8 m/s² |
| 35° | 0.48, 0.24 m | Hermite, last 30 % straight | 10° | 8° | none | 6 m/s² |
| 55° | free (stroke along d) | curved entry, 25° drop | 5° | none | 0° | 8 m/s² |

## Results (`docs/runs/e0_arm_only`)

All three throws are valid. Each separates within 5 ms of the planned release, with no recontact
and no floor contact before release.

| Angle | Past the rim | Release speed (plan) | Elevation | Height | Delivery | Effort |
|---|---|---|---|---|---|---|
| 15° | **1.712 m** | 2.48 m/s (2.41) | 10.9° | 1.67 m | 0.494 s | 0.88 s |
| 35° | **1.681 m** | 2.39 m/s (2.30) | 26.6° | 1.72 m | 0.510 s | 1.01 s |
| 55° | **1.428 m** | 2.34 m/s (2.39) | 43.6° | 1.84 m | 0.499 s | 1.02 s |

The release elevation falls 4–11° short of the command because the shot rolls off the opening
palm. The release speed is capped by the URDF speed of the shoulder: roll at 15° and 35°, pitch at
55°, at 98 % of its limit. The motors also bind:
- In the second half of the delivery, the shoulder and elbow commands reach 1.2–2.2× their limits
  and are clipped for 30–110 ms, while tracking stays within 0.03 rad.
- The brake asks for 5–10× the limits, and tracking there drops to 0.14–0.17 rad.

The landing is measured where the playback measures it: the shot centre within
`judging.landing_height_m` of resting height, with floor contact required. It is reported as the
radial distance past the circle's rim. A ballistic prediction from the release state is reported
alongside and agrees within 1 mm. `effort_arm_s` is Σ dt Σᵢ (τᵢ / τ_max,i)² over the seven arm
motors' actual torques from the start to the end of the follow-through. It is in seconds, and is
not comparable to E2's whole-body planned effort.

A throw is **valid** only if all of these hold:
- the shot separates by the commanded opening within ±80 ms of the planned release;
- it leaves forward and upward;
- the robot does not touch the floor before release or the shot after it;
- the landing is measured;
- the motion window completes;
- the fixture drifts by at most 4 mm, 1° and 0.025 rad;
- the arm stays within 1 % of its URDF speeds.

An invalid throw stays in `e0.csv` with its reasons, and appears as an x in the plots.

## Outputs

| File | Content |
|---|---|
| `config.yaml`, `base_config.yaml` | The settings used and the optimization.yaml they ran with |
| `preflight.json` | Per angle: delivery time, planned release speed and point, IK error, clearance, speed ratios |
| `status.json` | settling / preflight_complete / complete / failed (with the error) |
| `e0.csv` | One row per angle: validity, distance, release, effort, saturation, tracking |
| `e0_results.png/pdf`, `e0_torques.png/pdf` | Distance, speed, elevation and effort per angle; each arm motor's torque over its limit |
| `angle_XXdeg/reference.npz` | The plan at every physics step: t, q, dq, ddq, cradle position and velocity, support tilt |
| `angle_XXdeg/metrics.json` | Release, landing, ballistic prediction, effort, peak torque, saturation, tracking, fixture drift, validity |
| `angle_XXdeg/trace.csv` | Every physics step: shot state, arm q, dq, reference q, actual and requested torque, contact, slip, finger opening |
| `angle_XXdeg/rollout.npz` | qpos frames for `--view` and `--pictures` |
| `angle_XXdeg/filmstrip.png`, `throw.gif` | With `--pictures` |

## History

E0 was developed as the package `src/trajgen/` (22 files with sweep drivers, about 4,500
lines). It was merged into `src/traj_gen.py` on 2026-12-13, keeping only the code paths the
three winners use. The merged code reproduces the winners bit for bit: plan arrays, physics
rollout, metrics and trace. The last two sweeps (`e0_followthrough_pilot`, 13 trials, and
`e0_followthrough_campaign`, 32 trials) are in `archive/`. Each trial folder holds its resolved
config, which was written for the old package's keys.
