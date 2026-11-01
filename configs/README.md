# Config files 
<!-- : [//]: # build a pose, inspect it, then run its motion -->

We can change starting position, joint targets, phase timings, control gains, optimizer settings,
and more, through our own JSON config.

## The standing technique

This technique, the standing technique, will be our baseline. 
It is a sideway stance with the humanoid's right hand holding the shot against its neck
and the left hand stretching as far as it can, parallel to the ground, which is also 
how the right hand's upper arm link does. We write this in 
[examples/standing_sideways.json](examples/standing_sideways.json). We run this 
using the following command.



<!-- For the basic two-foot, sideways stance with the shot beside the neck and -->
<!-- both arms roughly level, use [examples/standing_sideways.json](examples/standing_sideways.json): -->

```bash
mjpython run_shotput.py --config configs/examples/standing_sideways.json --preview
```

The body faces world −y, sideways to the +x sector, with an untwisted torso.
The right elbow is raised and the left arm reaches toward the sector.
It opens paused so you can adjust the named joint angles before testing the
hold under physics. [Saved preview](../docs/standing_sideways_preview/phases/phase_sequence.png).

## Start with your own pose file

Copy the editable example into the same directory, so its relative parent path still works:

```bash
cp -n configs/examples/pose_lab.json configs/examples/my_pose.json
mjpython run_shotput.py --config configs/examples/my_pose.json --preview
```

Edit `my_pose.json`, then close and rerun the viewer to load your changes. `--preview` opens at **t=0, paused, with the shot attached**. Use the mouse to inspect the body and hand. Press **P** to simulate a hold under physics; **R** restores the initial pose and pauses. Preview holds the initial joint reference and prevents throwing.

Here is the shape of a small custom file saved in `configs/examples/`:

```json
{
  "extends": "../experiments/full_body.json",
  "description": "My first crouch experiment",
  "parameters": {
    "initial_pelvis_x_m": 0.15
  },
  "initial_base": {
    "pelvis_y_m": 0.0,
    "pelvis_yaw_rad": 0.0,
    "height_offset_m": 0.0,
    "align_foot": "lowest"
  },
  "postures": {
    "initial": {
      "left_hip_pitch_joint": -0.32,
      "left_knee_joint": 0.64,
      "left_ankle_pitch_joint": -0.32,
      "right_hip_pitch_joint": -0.32,
      "right_knee_joint": 0.64,
      "right_ankle_pitch_joint": -0.32,
      "right_shoulder_pitch_joint": -0.55,
      "right_elbow_joint": -0.92
    }
  },
  "run": {
    "paused": true,
    "speed": 0.25
  }
}
```

Angles are **radians**, positions meters, and durations seconds. As a first experiment, change both knees together and keep `hip_pitch + knee + ankle_pitch = 0` for each leg to keep its foot approximately level in this simplified sagittal posture. See the [leg IK diagram](../docs/planar_leg_ik.md) for the angle convention. These illustrative values do not certify balance.

The shot is repositioned to the hand site during reset and welded there. You do not have to separately enter ball coordinates when changing an arm pose. The grip offset and physical shot definition remain in the scene XML.

## Three ways to inspect the same file

| Goal | Command / config setting | What happens |
| --- | --- | --- |
| Inspect the exact starting geometry | `--preview` | Opens paused at t=0; P runs a physical hold |
| Save starting-pose pictures | `--preview --headless` | Saves t=0 body/hand images; no duration-long simulation |
| Test whether the pose holds up | `--hold --headless --duration 5` | Runs physics with the initial reference and shot held |
| Watch the configured movement | Omit `--preview` and `--hold` | Runs initial → power → release → recovery according to the mode |
| Move through poses with the ball attached | Set `run.release_shot` to `false` | Motion continues, but the shot weld stays active |

```bash
# Save initial geometry and a hand close-up.
python run_shotput.py --config configs/examples/my_pose.json \
  --preview --headless --output-dir docs/runs/my_pose_picture_001

# Let gravity and the controller test the pose. This can reveal an unstable pose.
python run_shotput.py --config configs/examples/my_pose.json \
  --hold --headless --duration 5 --render \
  --output-dir docs/runs/my_pose_hold_001

# Run the file's normal trajectory in the viewer.
mjpython run_shotput.py --config configs/examples/my_pose.json
```

A saved example of the supplied `pose_lab.json` preview is in [docs/configuration_preview](../docs/configuration_preview). Open the [body image](../docs/configuration_preview/phases/frame_00_body.png) and [hand image](../docs/configuration_preview/phases/frame_00_hand.png).

## Files and their responsibilities

```text
configs/
├── base.json                      shared trajectory and runtime defaults
├── experiments/
│   ├── balance.json               original free-base hold
│   ├── pelvis_supported.json      original supported baseline
│   ├── arm_only.json              original stationary arm experiment
│   ├── full_body.json             original standing whole-body experiment
│   ├── glide.json                 original glide-inspired baseline
│   └── optimized_glide.json       preserved optimized preset
├── controller/default.json        named joint gains, fixed poses, balance tuning, diagnostics
├── optimizer/glide_search.json    bounds, seeds, steps, order, objective, search durations
└── examples/
    ├── standing_sideways.json     basic two-foot shot-at-neck stance
    ├── pose_lab.json              starting-pose exploration
    └── slow_transition.json       four-pose motion with ball release disabled
```

| Section in an experiment | What to change |
| --- | --- |
| `parameters` | Existing scalar trajectory knobs: starting x, squat depth, arm angles, phase durations, release fraction, recovery duration |
| `initial_base` | Starting y/yaw, vertical offset, and which foot controls floor alignment |
| `postures.initial` | Named joint overrides applied to the initial target |
| `postures.power` | Named joint overrides for the glide weight-shift endpoint |
| `postures.release` | Named joint overrides for the end-of-push target |
| `postures.recovery` | Named joint overrides for the recovery target |
| `controller` | Inline partial overrides, or a JSON profile path, for gains and balance/posture defaults |
| `optimizer` | Inline partial overrides, or a JSON profile path, for the parameter search |
| `run` | Duration, speed, paused/start state, hold/preview flags, shot release, and camera azimuth |

The key called `postures.release` is the **end-of-push target**. The ball may detach earlier, at `release_fraction` of the push. It is not necessarily the actual joint pose at detachment.

## Inheritance and precedence

`extends` points to a parent JSON file. Paths in `extends`, `controller`, and `optimizer` are relative to **the file that declares them**, not the shell's current directory. You can keep custom files elsewhere if their parent paths remain valid or are absolute.

Objects merge recursively. Child scalar values replace parent values; lists replace entire parent lists. Unspecified joint overrides remain inherited. An empty object does not erase an inherited object. JSON does not support comments or trailing commas; use `description` for a note about the experiment.

The order is:

1. Shared `base.json` defaults and profiles.
2. Parent experiment(s).
3. The selected experiment file.
4. Command-line overrides such as `--set`, `--duration`, and `--speed`.
5. Preview/hold behavior requested by the command.

Example: change one gain for this experiment while inheriting all other tuning:

```json
{
  "extends": "../experiments/full_body.json",
  "controller": {
    "joint_gains": {
      "right_elbow_joint": {"kp": 140.0, "kd": 6.0}
    }
  }
}
```

When adding your own experiment, prefer a new child file to changing a preserved preset. Read `base.json` for all scalar parameter names and `controller/default.json` for the named joints and fixed posture values.

## Build a motion between configurations

Use [examples/slow_transition.json](examples/slow_transition.json) to see the four targets and timings together:

```bash
mjpython run_shotput.py --config configs/examples/slow_transition.json
```

It opens paused. Press P to play slowly, or G to move through checkpoints. Its shot stays attached throughout the movement because `run.release_shot` is false. Default finger targets also stay cupped in this setting; you can still override individual fingers explicitly. This is an illustrative motion, not a completed traveling glide.

For glide modes, the reference schedule is:

```text
initial ── settle_duration_s ──> initial
initial ── glide_duration_s ───> power
power   ── push_duration_s ────> release
release ── recovery_duration_s ─> recovery
```

Initial → power and power → release use the existing minimum-jerk interpolation. Recovery retains the original linear blend. A zero joint error is not guaranteed: these are targets tracked by torque control under physics.

The mode still chooses the motion structure. `full_body`, `arm_only`, and `pelvis_supported` go directly from initial to release; they do not use the power interval. `balance` holds the initial reference. Config files customize the existing structures; adding a new contact-driven glide state machine still requires controller code.

Start by changing one joint group and timing at a time. Named overrides are applied **after** generated mode defaults for their phase. Power begins as a copy of the initial posture, then receives mode-specific and explicit power targets. Release is built from power, then receives mode-specific and explicit release targets. Exported `pose_targets.json` shows the final result after all these steps, which is useful when a scalar parameter and a named override affect the same joint.

## Starting position and floor alignment

- `parameters.initial_pelvis_x_m` translates the initial pelvis along world x.
- `initial_base.pelvis_y_m` translates it along world y.
- `initial_base.pelvis_yaw_rad` rotates the initial base around world z.
- `initial_base.align_foot` can be `auto`, `left`, `right`, `lowest`, or `none`.
- `auto` preserves the historical rule: right foot for glide modes, left otherwise.
- `lowest` places the lowest vertex of either foot on the floor; the other foot may remain raised.
- `height_offset_m` is added after that alignment. Positive lifts the robot; negative lowers it into the floor. With `none`, the offset is relative to the XML base height.

Yaw changes the geometric initial orientation; it does not automatically retarget the controller's world-axis balance/throw logic. Use previews to inspect new headings before designing their dynamic control.

`run.camera_azimuth_deg` sets the viewing angle relative to the initial body
heading. Changing it rotates the camera; changing `initial_base.pelvis_yaw_rad`
rotates the robot. The basic sideways preset uses an oblique view so the
right-facing head, held shot, and both raised arms are visible.

## Keep and replay experiments

Every individual run saves:

- `resolved_config.json`: all inherited parameters, complete profiles, named poses, and effective CLI overrides. It has no external config-file dependencies.
- `run_info.json`: Python/MuJoCo/NumPy versions and source/scene hashes for comparing runs.
- `pose_targets.json`: generated initial/power/release/recovery targets by joint name, plus the initialized pelvis, foot, and ball measurements.
- For physical headless runs: `metrics.json`, `telemetry.npz`, and `motion_diagnostics.png`.
- For rendered runs: `phases/` with individual pictures and snapshot measurements.
- For searches: `initial_config.json`, `optimization_results.json`, and `optimized_config.json`.

The default output is a new timestamped folder under `docs/runs/`, including for comparisons. Explicit output folders containing earlier results are protected; choose a fresh folder or deliberately pass `--overwrite`. Older archived results in `docs/` remain untouched. Move selected results out of ignored `docs/runs/` when you want to track them in Git.

Replay a resolved config:

```bash
mjpython run_shotput.py \
  --config docs/runs/my_pose_picture_001/resolved_config.json
```

Preview snapshots retain their effective preview/hold flags. To run a throw, use your original source config without `--preview`, or edit those run flags in a copied snapshot. Replaying also needs the same code and scene assets; the config snapshot freezes settings, not the robot meshes or program.

The comparison suite reads the same preserved presets as single runs and saves each experiment's resolved config and arrays under `experiments/MODE/`.

## Optimization and remaining constants

`--mode optimized_glide` loads the original saved preset. A new search is explicit:

```bash
python run_shotput.py --config configs/experiments/glide.json \
  --headless --optimize --max-evals 35
```

The search starts from the selected config, including its controller tuning and pose overrides. Bounds, six historical seed candidates, step sizes, refinement order, evaluation/verification durations, and objective weights are in `optimizer/glide_search.json`. The default has 12 named dimensions; the implementation also supports another valid list of dimensions. Seed dictionaries must contain exactly those names.

If a chosen initial parameter is outside search bounds, optimization reports the conflict so you can change the bounds. Previewing and ordinary simulation do not apply optimizer bounds. An explicit named pose can override a scalar that the optimizer is trying to vary; remove that override when you want that scalar to affect the target.

Physical masses, joint axes/limits, friction, geometry, grip offset, and timestep belong in XML. The existing ballistics/dynamics physical constants still need to agree with that XML. Mathematical interpolation coefficients, array indexing, and visual formatting remain in Python. Experiment and controller tuning numbers have moved to config files.

## Preservation and validation

The migration retains all six original parameter sets, including the optimized preset, all controller gain/pose values, and every search seed/bound/step. Full trajectories and keyframes for all six modes matched their pre-migration arrays exactly. An eight-evaluation search reproduced the original evaluation history and results. Existing archived artifacts were checked for changes. See [the migration verification report](../docs/configuration_migration.json) for the exact comparison counts and starter-example measurements.

Validation reports unknown fields/joints, duplicate JSON keys, inheritance cycles, nonfinite numbers, invalid timing, and explicit joint targets outside model limits. It does not certify that a reachable pose balances or that a motion is a legal shot put.

```bash
python -m unittest discover -s tests -v
```
