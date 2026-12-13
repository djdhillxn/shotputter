# E0 — Fixed-base Cartesian trajectory generation

A deliberately simple precursor to E1 (maximum distance) and E2 (minimum effort at a target distance). The existing whole-body optimizer and playback implementation are unchanged. E0 uses the same H1-2, arena, 4 kg / 110 mm free shot, physical contact model and motor limits. It is an **externally supported experiment**, not a legal or dynamically balanced sporting throw.

## Run

From the repository root in the existing `shotputter` environment (see the main README for installation):

```sh
python -m unittest discover -s tests -p test_trajgen.py -v
python -m src.trajgen --preflight-only --out docs/runs/e0_preflight
python -m src.trajgen --out docs/runs/experiments/110mm/e0_arm_only
```

The first command checks the analytic timing and the actual MuJoCo fixture (the latter is skipped only if MuJoCo is missing). The second runs initial grasp settling and the three-angle kinematic preflight, but does not throw. The third repeats the deterministic initialization, generates three references and executes them. All commands run on CPU; no GPU, new dependencies, IPOPT trajectory solve, or E1/E2 experiment config is needed. The default keyframe uses the existing static stance solve during initialization (and therefore the environment's `cyipopt`), not a trajectory optimization.

For a quick start from an existing validated 4 kg run, optionally bypass the static stance solve. The code reads **only** its initial pose and cradle center, never its motion, optimized torques, release velocity or landing:

```sh
python -m src.trajgen \
  --start-run docs/runs/experiments/110mm/e1_cap_100/start_01 \
  --out docs/runs/e0_from_archived_start
```

The above run directory is present in the project archive used to develop E0. Substitute another matching 4 kg / 110 mm run if needed. For the primary report experiment, prefer the default keyframe initialization to avoid conditioning the comparison on a whole-body solution. Always use the same initialization across all three angles in a campaign.

For pictures, add `--pictures` to a fresh execution. This calls the repository's existing `playback.save_pictures` renderer and saves a filmstrip and GIF for each rollout. Offscreen GL must be available (e.g. `MUJOCO_GL=osmesa` on a suitable Linux CPU environment); rendering errors are saved separately and do not invalidate the physics. On macOS use the existing working MuJoCo rendering setup.

## Protocol and defaults

The independent variable is the **prescribed delivery angle** in the world x-z plane (15°, 35°, 55°). The arena's sector is along +x. The right shoulder, elbow and wrist (7 motors) are active, and the 12 right fingers close/open under their existing joint controller. A world weld holds the floating pelvis; scalar equality constraints hold the 12 legs, torso, left arm and left fingers (32 joints). Their motor commands are zero. The solver-enforced fixture is checked for drift on every accepted physics step; the shot has no fixture constraint. No `qpos` or `qvel` overwrite occurs during the throw. The initial grasp is settled once and the same physical snapshot is restored before every angle.

For each angle, the nominal wrist-carried shot center is generated as a straight line of common length `L` with the initial wrist orientation held constant. Sequential bounded damped least-squares IK computes joint positions, and a cubic spline over arc length produces smooth joint references. The time law is `s(u) = 2u^3-u^4`, where `u=t/T`, so the nominal release speed is `2L/T`, not zero. A C2 braking extension follows along the same line; total stroke length is `L(1+B/T)` for delivery duration `T` and brake duration `B`.

Default `T=0.30 s`, `B=0.12 s`. The preflight considers `L = 0.24, 0.20, 0.16, 0.12 m` in descending order and uses the longest one passing the same position, wrist orientation, joint-range, collision and reference-speed checks at every angle (including braking). This is a geometry/speed screen, not tuning based on realized distance. If none pass, no throws are run. The reference path is only a nominal cradle center; the physical shot may slip, leave late, or fail to separate.

Control uses the robot mass matrix, bias and passive terms at the realized configuration, nominal payload acceleration/gravity compensation mapped through the wrist-point Jacobian, and existing joint PD gains. The nominal payload force is used only to calculate motor commands; no external force is applied to the shot. The existing `apply_torques` saturates commands and executes contact-checked physics at the model timestep (0.5 ms, adaptive substeps if required). Fingers start opening 5 ms before the nominal endpoint and open over 60 ms (from the base playback config). The actual shot release is determined by the same hand-separation detection as E1/E2. A release may occur during braking. The E0 timing window is deliberately distinct (±80 ms vs E1/E2's ±25 ms); the actual timing error is reported for every separation.

Settings are in `configs/trajgen/arm_only.yaml`. CLI overrides apply equally to all angles:

```sh
python -m src.trajgen --angles 15 35 55 --delivery-s 0.40 --out docs/runs/e0_slower
python -m src.trajgen --stroke-m 0.16 --preflight-only --out docs/runs/e0_short_check
```

Do not tune individual angles independently or silently discard failed shots. A change of delivery time or shared stroke is a **new campaign**, not another attempt at the same setting. Use a new output directory for each campaign; the runner rejects nonempty directories. No expensive optimizer restarts are involved.

## Outputs

| File | Content |
|---|---|
| `e0_config.yaml`, `base_config.yaml` | Resolved experiment and model/keyframe/playback settings |
| `initial_state.npz` | Common settled qpos, qvel, motor commands, cradle center and fixture references |
| `preflight.json` | All tested common lengths, angle-specific failures, accepted-path diagnostics |
| `status.json` | Initialization, preflight or execution status; failures are explicit |
| `angle_15deg/reference.npz` (etc.) | Nominal arm q, dq, ddq, time, path direction, cradle point |
| `angle_15deg/metrics.json` | Physical release, landing, prediction, normalized effort, peak torques, saturation, tracking, fixture drift, validation |
| `angle_15deg/trace.csv` | Per-step shot position/velocity, reference and actual arm states, requested and actual motor torques, contact and release flags |
| `angle_15deg/rollout.npz` | Physics qpos frames and timestamps for rendering |
| `e0.csv`, `summary.json` | All three settings, including invalid outcomes, convenient for paper figures |
| `e0_results.pdf/png`, `e0_torques.pdf/png` | Four-panel result figure and per-joint normalized torque traces |
| `angle_15deg/filmstrip.png`, `throw.gif` | Optional rendered physics |

The measured landing uses E1/E2's shot-center height threshold and radial distance past the circle rim, with actual floor contact additionally required. Horizontal flight range is saved separately; a negative past-rim distance means it landed inside the circle. Sector membership is reported but is not E0's validity criterion, because the fixture is not a sporting technique. A ballistic prediction is never substituted for an unmeasured landing.

`effort_arm_s` is `sum dt * sum_i (tau_i / tau_URDF,i)^2` over the fixed delivery+braking window for the **seven arm motors**, with an additional value through actual release. It uses generalized actuator forces from physics, not requested commands, and excludes the artificial fixture, fingers, settling and stationary flight. The units are seconds, not joules. The normalization matches E2, but this reduced set of motors, motion window and executed (rather than optimized) torque measure mean the raw effort is not directly comparable to E2's full-body plan effort. Any interrupted motion is marked incomplete. The actual reference-tracking speed ratio uses the URDF speed limits, not a newly invented velocity actuator.

A valid E0 run requires physical commanded separation within the E0 timing window, measured landing, no prior floor hit or subsequent robot contact, no rejected physics step, acceptable fixture drift and actual arm speed within 1% of the URDF limits during motion. An invalid run remains in `e0.csv` and uses an `x` in the figures. Exit code 2 means the campaign completed but one or more throws were invalid; an exception is an initialization/preflight/runtime failure. Inspect `status.json` and the relevant per-angle trace before tuning anything.

The fixture and rollout need a real MuJoCo execution to validate. The three default angles are a proposed experimental grid, not observed release angles or an established optimum.
