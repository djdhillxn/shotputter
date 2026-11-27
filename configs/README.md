<!-- # another one bites the dust -->
# Configuration guide


<!-- #### what we dowe have here -->
## The robot and the scene

In our standing technique, we can see that the
body initially faces world −y, sideways to the +x sector, with an untwisted torso.
The right elbow is raised and the left arm reaches toward the sector.

<!-- It opens paused so you can adjust the named joint angles before testing the
hold under physics. [Saved preview](../docs/standing_sideways_preview/phases/phase_sequence.png). -->



<!-- Both XML and Python are necessary. ** -->
<!-- We have XML [assets/h1_2_shotput_scene.xml](assets/h1_2_shotput_scene.xml) describing the machine and throwing arena. -->
<!-- Python decides how it moves over time. -->
<!-- The runner loads [assets/h1_2_shotput_scene.xml](assets/h1_2_shotput_scene.xml), which contains its **own robot definition**.  -->
<!-- It does not include `h1_2_description/h1_2.xml`. Editing that other XML does not change this scene. -->

| Scene element | Meaning | Typical task |
| --- | --- | --- |
| `<compiler>` | Angle units, mesh paths | Keep radians and asset paths consistent |
| `<option>` | Timestep, gravity, integrator | Numerical-accuracy experiments |
| `<body>` / `<inertial>` | Link hierarchy, frames, mass, inertia | Audit the physical model |
| `<joint>` | Rotation axis, range, damping, force bounds | Check available motion and limits |
| `<geom>` | Collision/visual shape, friction, collision masks | Ground and shot/robot interaction; physical grasp |
| `<site>` | Reference point attached to a body | Hand/foot targets and Jacobians; a site is not a grasp |
| `<actuator><motor>` | Joint drive and control range | Audit torque bounds |
| `<sensor>` | Model measurements | Observations; code also reads simulator state directly |
| `<visual>`, lights, materials | Appearance/render settings | Improve inspection images |

We refer to the [XML readthedocs](https://mujoco.readthedocs.io/en/stable/XMLreference.html) by MuJoCo
which defines these elements and contact-filter bitmasks.
We obtain the following details for our scene.
<!-- [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) -->
- The shot is a free body. All palm/finger and robot collision meshes accept shot contact; collisions remain enabled after separation. Visual duplicates remain non-colliding.
- `right_hand_site` is a nominal initialization/kinematics reference. Reset fits a nearby collision-free center against every robot surface; impossible poses raise an error. A feasible placement does not guarantee a stable grasp.
- The scene has no equality constraint: nothing holds the shot (or the pelvis).
- The physics playback of a planned throw opens the right fingers over 60 ms, starting 5 ms before the planned release. `release_time_s` in results is measured separation; early separation is `grip_loss`, in a hold too.
- Each physics step is checked against penetration limits of 1 mm into the robot and 10 mm into the floor. Difficult impacts retry using smaller physical steps. An unresolved violation pauses/rejects the run without displaying or scoring the failed state. See [contact tolerances](../README.md#numerical-tolerance-and-failure-handling).
- The elbow's ±18 N·m and shoulder-pitch's ±40 N·m are **configured model bounds**. Clipping enforces them. Changing bounds changes the robot under evaluation. URDF velocity limits are audited but not enforced by a velocity-limiting controller.
- The dynamics and ballistics code reads the shot's mass and radius and gravity from the loaded model. `src/shot.py` rejects a shot that breaks the rules (7.26 kg, 110–130 mm diameter).

`assets/h1_2_description/*.urdf` describes structure and limits for inspection/interchange; it does not execute this controller. STL meshes supply shapes referenced by the XML. Keep the asset directory with the project.

Audit the actual scene separately from the existing robot-only audit:

```bash
python -m src.inspect_h1 --xml assets/h1_2_shotput_scene.xml \
  --save-json docs/runs/scene_audit.json
```

<!-- `shotputter_on_webots/worlds/TheThrowingCircle.wbt` is a separate early arena without a running H1-2 shot-put controller. These commands do not launch it. The course brief in `cs580_final_project.pdf` names Webots as the default; settle the MuJoCo platform choice with the instructor early if that has not already been arranged. -->

<!-- above is the description of the world for the throwing arena which we previouysly had the main readme file but now we detail it here -->

## A minimal file

```json
{
  "extends": "../base.json",
  "description": "What this pose is.",
  "start_pose": {
    "planted_foot": "left",
    "planted_foot_xy_m": [0.60, -0.15],
    "planted_foot_heading_deg": -20.0,
    "other_foot": "toe"
  },
  "waypoints": [
    { "name": "my_pose", "hold_duration_s": 1.0, "posture": { "left_knee_joint": 0.42 } }
  ]
}
```

`base.json` supplies everything else (run length, camera, controller tuning). A file only
states what differs from it. Joints you leave out of the first posture are zero, except the
fingers, which take the held grip of `controller/default.json`, so list every joint you care
about.

## `start_pose`: where the robot stands at t = 0

The robot is placed by **one planted foot**: that sole is put flat on the floor at the
given point and heading, and the rest of the body follows from the joint angles of
waypoint 1. There is no separate pelvis position: it is whatever the legs make it.

| Key | Meaning | Default (base.json) |
|---|---|---|
| `planted_foot` | `"right"` or `"left"`: the foot placed flat on the floor | `"right"` |
| `planted_foot_xy_m` | `[x, y]` of that foot on the floor (its ankle point), m | `[-0.28, -0.15]` |
| `planted_foot_heading_deg` | which way that foot's toes point | `-90.0` |
| `other_foot` | `"free"`: wherever the joint angles put it (may hover or dip into the floor). `"toe"`: its ankle pitch is bent until the toe just touches the floor, heel up (the closest such angle to the one you gave) | `"free"` |
| `other_foot_xy_m` | `[x, y]` of the other foot (its ankle point), m. With `balance_solve.on` the solve holds that foot flat there, and the planted foot at its own spot, instead of near where the joint angles put them. `null`: not held (needs `balance_solve.on`) | `null` |
| `other_foot_heading_deg` | which way the other foot's toes point; set together with `other_foot_xy_m` | `null` |
| `raise_m` | lift the whole robot by this much (m), e.g. to start a few mm above the floor | `0.0` |
| `holding_shot` | `true`: the shot is in the right hand. `false`: no shot in the hand (a pose after the throw, e.g. the finish): the balance solve balances the robot alone and leaves the arm as posed, and the simulator leaves the shot on the floor out in the sector | `true` |

With `balance_solve.on`, both feet end flat, so `other_foot` is not used.

## `balance_solve`: settle the start pose so it can stand

Off unless you turn it on. When on, the solver (`src/stance.py`) moves the **legs, the
base and the throwing arm** as little as it can from your pose until both soles are flat,
the centre of mass is over the chosen weight split and the shot rests palm-up. The planted
foot may move too, unless `start_pose.other_foot_xy_m` holds both feet. The result is written back as each waypoint's `solved.posture`.
With `start_pose.holding_shot: false` it balances the robot without the shot and moves only the
legs and the base. Check a pose with `python -m src.stance FILE` (report) and store its solve with
`python -m src.stance FILE --write-solved`.

| Key | Meaning | Default |
|---|---|---|
| `on` | run the solve | `false` |
| `left_foot_weight` | share of body weight on the left foot, 0 to 1 (0.15 = 15% left, 85% right) | `0.5` |
| `foot_spacing_scale` | scale the distance between the feet (1 = as posed) | `1.0` |
| `shot_in_palm` | also turn the right hand palm-up under the shot | `true` |
| `leg_joint_margin_rad` | keep leg joints this far inside their limits | `0.06` |
| `max_torque_fraction` | every body motor holds the stance within this share of its torque limit | `0.7` |
| `pelvis_heading_deg` | turn the pelvis to this heading; `null`: wherever the solve leaves it | `null` |
| `max_trunk_tilt_deg` | keep the pelvis and the torso within this of upright (otherwise, when the hip yaw limits bind, the solve may get a turn by leaning the trunk over); `null`: no limit | `null` |

## `waypoints`

Waypoint 0 is the pose. A file may list more waypoints for the explorer's timeline; the
simulation uses only waypoint 0 (later ones are resolved only for their "solved" records).

| Key | Meaning |
|---|---|
| `name` | label |
| `hold_duration_s` / `transition_duration_s` / `duration_s` | the explorer's timeline: seconds from the previous waypoint to this one. The simulation does not use them |
| `posture` | `{joint_name: radians}`; joints left out keep the previous waypoint's value |
| `solved` | **written by the code, do not edit.** All 51 joint angles the robot actually targets here (`posture`), and for the balance-solved waypoint 0 the pelvis pose and foot headings. Kept up to date by every `run_shotput.py` run and by `python -m src.stance FILE --write-solved` |

## Other sections you may meet

| Key | Meaning |
|---|---|
| `extends` | parent file; this file only overrides what it states |
| `run` | viewer/run options: `duration_s`, `speed`, `paused`, `start_time_s`, `camera_azimuth_deg` (relative to the start heading) |
| `controller` | joint gains, finger grip, CoM balance gains, hold diagnostics and shot-contact tolerances (`controller/default.json`); a file may override parts of it |




<!-- ABOVE ARE THE CONTENTS FROM THE POSE GUIDE -->
<!-- THIS IS WHERE THE OLD CONFIGS README FILE STARTS -->



## Interactive Waypoint Explorer
To inspect, visualize, and edit trajectory waypoints (such as `the_pilot.json`) through an interactive visual matrix:
```bash
python waypoint_explorer.py
```
This serves a standalone browser visualizer at `http://localhost:8050/waypoint_explorer.html` (with a pure white background, color-coded positive/zero/negative values, change-detection badges, inline angle/stepper editors, and 1-click direct saving to `configs/waypoints/`). Its **New File**
button starts a new pose file in `configs/waypoints/` (it never overwrites one).
You can also open [waypoint_explorer.html](../waypoint_explorer.html) directly in any browser.

We also follow other articles/websites for more reference such as follows.
- <https://www.docs.quadruped.de/projects/h1/html/h1-2_overview.html>
- <https://marketing.unitree.com/article/en/H1-2/User_Manual.html>

<!-- ## Start with your own pose file -->
## BYOP: Bring your own pose
In the main readme one can find detailed section describing the standing technique. Let's talk 
about what we can do to modify it.

Copy a keyframe file into the same directory, so its relative parent path still works:

```bash
cp -n configs/waypoints/the_pilot.json configs/waypoints/my_pose.json
mjpython run_shotput.py --config configs/waypoints/my_pose.json --preview
```

Edit `my_pose.json` and save it: the open viewer reloads it by itself (`--no-watch` turns that off). `--preview` opens at **t=0, paused, with the shot in the hand**. Use the mouse to inspect the body and hand. Press **P** to simulate a hold under physics; **R** reloads the file, restores the initial pose and pauses. Preview holds the initial joint reference and prevents throwing.

Here is the shape of a small custom file saved in `configs/waypoints/`:

```json
{
  "extends": "../waypoints/the_pilot.json",
  "description": "The pilot with less weight on the left foot",
  "balance_solve": {
    "left_foot_weight": 0.25
  },
  "run": {
    "paused": true,
    "speed": 0.25
  }
}
```

Objects merge into the parent's, but a list replaces the parent's list whole: a `waypoints` list in a
child file replaces the pilot's pose, so edit the pose in a copy of the file.

Angles are **radians**, positions meters, and durations seconds. As a first experiment, change both knees together and keep `hip_pitch + knee + ankle_pitch = 0` for each leg to keep its foot approximately level in this simplified sagittal posture. These illustrative values do not certify balance.

Reset fits the shot near the hand site without intersecting any robot collision surface. Impossible starting poses are rejected. You do not enter ball coordinates separately. After reset only MuJoCo contact and gravity move the shot; see [the contact model](../README.md#the-shot-in-the-hand-the-contact-model).

## Make a pose stand: the `balance_solve` section

A hand-written pose is a *human prior*: it is usually not in static equilibrium on the robot (a foot tilts, the CoM is outside the feet, or the palm cannot carry a free 7.26 kg ball). Turn on the stance solve and reset replaces the prior with the **nearest pose that stands**:

```json
"balance_solve": {
  "on": true,
  "left_foot_weight": 0.5,
  "foot_spacing_scale": 1.0,
  "shot_in_palm": true,
  "leg_joint_margin_rad": 0.06
}
```

| Key | Meaning |
| --- | --- |
| `on` | Off by default. `the_pilot.json`, `the_final_resting_one.json` and `an_intermediate_position.json` turn it on. |
| `left_foot_weight` | Fraction of body weight on the **left** foot (0 = all on the right/back foot). The CoM is placed on that point between the sole centres. |
| `foot_spacing_scale` | Scales the distance between the feet relative to the prior (1.0 keeps the prior's foot spacing). |
| `shot_in_palm` | Also adjust the right shoulder/elbow/wrist so the palm faces up, the ball clears the body, and every arm joint's static load stays under 60% of its actuator limit. Without this the ball rolls off any non-palm-up hand. |
| `leg_joint_margin_rad` | Leg joints stay at least this far inside their limits. |
| `pelvis_heading_deg` | Turns the pelvis to this heading (`null`: free). |
| `max_trunk_tilt_deg` | Keeps the pelvis and torso within this of upright (`null`: no limit). |

With `start_pose.other_foot_xy_m` and `other_foot_heading_deg` set, both feet are held flat where the file puts them (the no-step start, `the_pilot.json`). What it changes: the floating base, the 12 leg joints (both soles flat on z = 0, foot yaw and placement near the prior), and, with `shot_in_palm`, the right arm. Torso, left arm and fingers stay at the prior. Later waypoints that inherited a joint from waypoint 0 inherit the solved value; joints a waypoint sets explicitly are kept. The left-foot toe brace (`start_pose.other_foot: "toe"`) is skipped, since both feet end flat. While holding the initial pose the controller's balance loop holds the solved CoM.

Print what the solve changed, joint by joint:

```bash
python -m src.stance configs/waypoints/the_pilot.json
```

`python -m src.stance FILE --write-solved` (and every `run_shotput.py` run) writes a read-only `"solved"` entry into each waypoint: all 51 joint angles and, for the balance-solved waypoint 0, the solved world yaw of the pelvis, chest and both feet, the weight share and the floating base. The explorer shows these in each waypoint header; a waypoint that was never solved shows "—", and editing a joint clears the stale values. The controller ignores `solved`.

## Three ways to inspect the same file

| Goal | Command / config setting | What happens |
| --- | --- | --- |
| Inspect the exact starting geometry | `--preview` | Opens paused at t=0; P runs a physical hold |
| Save starting-pose pictures | `--preview --headless` | Saves t=0 body/hand images; no duration-long simulation |
| Test whether the pose holds up | `--headless --duration 5` | Runs physics with the pose held and the shot in the hand (needs `balance_solve.on`) |
| Watch the hold | Omit `--preview` | Holds the pose under physics in the viewer |

```bash
# Save initial geometry and a hand close-up.
python run_shotput.py --config configs/waypoints/my_pose.json \
  --preview --headless --output-dir docs/runs/my_pose_picture_001

# Let gravity and the controller test the pose. This can reveal an unstable pose.
python run_shotput.py --config configs/waypoints/my_pose.json \
  --headless --duration 5 --render \
  --output-dir docs/runs/my_pose_hold_001

# Hold the pose in the viewer.
mjpython run_shotput.py --config configs/waypoints/my_pose.json
```

## Files and their responsibilities

```text
configs/
├── base.json                      shared defaults of the keyframe pose files
├── waypoints/                     the keyframe pose files
│   ├── the_pilot.json             the balanced start, both feet where they stay
│   ├── the_one_after_the_initial_stance.json   turned toward the sector
│   ├── the_release_position.json  the instant before the shot leaves the hand
│   ├── the_final_resting_one.json the finish after the throw, without the shot
│   └── an_intermediate_position.json  an intermediate keyframe (two waypoints)
├── controller/default.json        named joint gains, finger grip, balance gains, diagnostics, shot contact
└── trajopt/                       the trajectory optimization and its physics playback (YAML)
    ├── optimization.yaml          every setting of the solve, and of the playback (its playback: section)
    └── *.yaml                     variants: extends it and states what differs
```

| Section in a pose file | What to change |
| --- | --- |
| `start_pose` | The planted foot's spot and heading, the other foot, the vertical offset, the shot in the hand |
| `balance_solve` | Whether and how the pose is settled into a stance that stands |
| `waypoints` | The pose's joint angles (waypoint 0) |
| `controller` | Inline partial overrides, or a JSON profile path, for gains, balance gains and the finger grip |
| `run` | Duration, speed, paused/start state, preview flag, and camera azimuth |

## Inheritance and precedence

`extends` points to a parent JSON file. Paths in `extends` and `controller` are relative to **the file that declares them**, not the shell's current directory. You can keep custom files elsewhere if their parent paths remain valid or are absolute.

Objects merge recursively. Child scalar values replace parent values; lists replace entire parent lists. Unspecified joint overrides remain inherited. An empty object does not erase an inherited object. JSON does not support comments or trailing commas; use `description` for a note about the experiment.

The order is:

1. Shared `base.json` defaults and profiles.
2. Parent experiment(s).
3. The selected experiment file.
4. Command-line overrides such as `--duration` and `--speed`.
5. Preview behavior requested by the command.

Example: change one gain for this experiment while inheriting all other tuning:

```json
{
  "extends": "../waypoints/the_pilot.json",
  "controller": {
    "joint_gains": {
      "right_elbow_joint": {"kp": 140.0, "kd": 6.0}
    }
  }
}
```

When adding your own pose, prefer a new child file to changing one of the keyframes. Read `base.json` for all the settings and `controller/default.json` for the named joints and the finger grip.

## Starting position and floor alignment

- `start_pose.planted_foot_xy_m` and `planted_foot_heading_deg` put the planted foot's sole flat on z = 0 at that ankle point and heading; the rest of the body follows from the joint angles.
- `start_pose.raise_m` is added after that alignment. Positive lifts the robot; negative lowers it into the floor.

`run.camera_azimuth_deg` sets the viewing angle relative to the initial body
heading. Changing it rotates the camera; changing `start_pose.planted_foot_heading_deg`
rotates the robot. The keyframe files use an oblique view (45 deg) so the head, the
held shot, and both arms are visible.

## Keep and replay experiments

Every individual run saves:

- `resolved_config.json`: all inherited settings, the complete controller profile, and effective CLI overrides. It has no external config-file dependencies.
- `run_info.json`: Python/MuJoCo/NumPy versions and source/scene hashes for comparing runs.
- `pose_targets.json`: the pose's joint targets by joint name, plus the initialized pelvis, foot, and ball measurements.
- For physical headless runs: `metrics.json`, `telemetry.npz`, and `motion_diagnostics.png`.
- For rendered runs: `phases/` with individual pictures and snapshot measurements.

The default output is a new timestamped folder under `docs/runs/`. Explicit output folders containing earlier results are protected; choose a fresh folder or deliberately pass `--overwrite`. Older archived results in `docs/` remain untouched. Move selected results out of ignored `docs/runs/` when you want to track them in Git.

Replay a resolved config:

```bash
mjpython run_shotput.py \
  --config docs/runs/my_pose_picture_001/resolved_config.json
```

Preview snapshots retain their preview flag. To hold the pose under physics, use your original source config without `--preview`, or edit that flag in a copied snapshot. Replaying also needs the same code and scene assets; the config snapshot freezes settings, not the robot meshes or program.

## Optimization and remaining constants

The trajectory optimization of the throw and its physics playback have their own YAML configs in `trajopt/`; the main [README](../README.md) shows how to run them. Every setting of the solve (knots, bounds, margins, weights, rounds, IPOPT options, and the keyframe pose files it starts from) is in [trajopt/optimization.yaml](trajopt/optimization.yaml), the default, and every setting of the physics playback (timing, gains, tracker, what counts as landed or fallen) in its `playback:` section. A variant file starts with `extends: optimization.yaml` and states only what differs; pass it with `--config FILE` (also for `--play`/`--view`, which otherwise use the run's own `config.yaml`). Each start of a run saves the config it used as `config.yaml`, so `--config RUN_DIR/start_00/config.yaml` repeats it.

Physical masses, joint axes/limits, friction, geometry, grip offset, and timestep belong in XML. The ballistics and dynamics code reads the shot's mass and radius and gravity from it. Mathematical interpolation coefficients, array indexing, and visual formatting remain in Python. Experiment and controller tuning numbers have moved to config files.

<!-- ## Preservation and validation

The migration retains all six original parameter sets, including the optimized preset, all controller gain/pose values, and every search seed/bound/step. Full trajectories and keyframes for all six modes matched their pre-migration arrays exactly. An eight-evaluation search reproduced the original evaluation history and results. Existing archived artifacts were checked for changes. See [the migration verification report](../docs/configuration_migration.json) for the exact comparison counts and starter-example measurements.

Validation reports unknown fields/joints, duplicate JSON keys, inheritance cycles, nonfinite numbers, invalid timing, and explicit joint targets outside model limits. It does not certify that a reachable pose balances or that a motion is a legal shot put.

```bash
python -m unittest discover -s tests -v
``` -->

## Complete experiments catalog and runner guide

Run these commands from `580/shotputter` with the `shotputter` conda environment active.
On macOS:
- Use **`mjpython`** for interactive viewer playback (`P` to play/pause, `N` for single step, `G` for checkpoint, `R` to reset).
- Use **`python`** for `--headless` physics rollouts, quantitative metrics, and saved telemetry plots.

### The keyframe files

| Keyframe | Config file | The pose | Primary interactive viewer command |
| :--- | :--- | :--- | :--- |
| **The pilot** | [`waypoints/the_pilot.json`](waypoints/the_pilot.json) | The balanced start: both feet where they stay through the throw (no step), shot in the cradled palm | `mjpython run_shotput.py --config configs/waypoints/the_pilot.json --preview` |
| **Turned** | [`waypoints/the_one_after_the_initial_stance.json`](waypoints/the_one_after_the_initial_stance.json) | Turned toward the sector, weight on the left foot, right foot on its toe | `mjpython run_shotput.py --config configs/waypoints/the_one_after_the_initial_stance.json --preview` |
| **Release** | [`waypoints/the_release_position.json`](waypoints/the_release_position.json) | The instant before the shot leaves the hand | `mjpython run_shotput.py --config configs/waypoints/the_release_position.json --preview` |
| **Finish** | [`waypoints/the_final_resting_one.json`](waypoints/the_final_resting_one.json) | The finish after the throw, balanced without the shot | `mjpython run_shotput.py --config configs/waypoints/the_final_resting_one.json --preview` |
| **Intermediate** | [`waypoints/an_intermediate_position.json`](waypoints/an_intermediate_position.json) | An intermediate keyframe (two waypoints) | `mjpython run_shotput.py --config configs/waypoints/an_intermediate_position.json --preview` |

The turned and release keyframes are snapshots of a pose passed through in motion: they have no balance solve, so they can be previewed but not held.

---

### Command quick-reference by task

#### 1. Inspecting starting poses (Interactive preview)
Open paused at $t=0$ with the shot initialized without overlap near the hand. Use the mouse to rotate, pan, and inspect joint angles:
```bash
mjpython run_shotput.py --config configs/waypoints/the_pilot.json --preview
```

#### 2. Testing static balance under physics (5-second hold)
Let gravity and joint feedback act without releasing the shot to see if the pose balances or falls:
```bash
# Interactive viewer hold (press P to unpause and watch)
mjpython run_shotput.py --config configs/waypoints/the_pilot.json --paused

# Headless hold evaluation with saved telemetry and GRF diagnostics
python run_shotput.py --config configs/waypoints/the_pilot.json \
  --headless --duration 5.0 --output-dir docs/runs/pilot_hold_001
```

#### 3. Measuring a hold and exporting diagnostic figures (Headless)
Save `metrics.json`, `telemetry.npz`, `motion_diagnostics.png` and body/hand snapshots:
```bash
python run_shotput.py --config configs/waypoints/the_pilot.json \
  --headless --render --output-dir docs/runs/pilot_render_001
```

The throw itself is planned by the trajectory optimization and played back in physics with `python -m src.traj_opt` (see the main README).

#### 4. Handy viewer shortcuts (While inside `mjpython`)

<!-- | Key | Action | -->

**`P`** for Playing / Pausing physics simulation,
**`N`** to advance physics by one timestep ($0.0005\text{ s}$).
**`F`** advances physics by approximately $0.05\text{ s}$.
**`G`** allows for jumping to the next inspection phase checkpoint (after the last one, it advances $0.25\text{ s}$).
Finally, we have **`R`** to reload the pose file and reset simulation to $t=0$ initial posture and pause. **`Esc`** is to exit the MuJoCo viewer.

The viewer opens frozen at **t = 0** with the shot in the hand. Pausing freezes time; it does not
test whether the pose balances, so press **P** to let gravity and the controller act. Use the mouse
to orbit, pan, and zoom; the overlay shows the time, the controller interval and the measured shot
contact. The viewer displays a copy of the simulation state: mouse perturbations and state sliders
on that copy do not drive the controller's physics. These keys are `run_shotput.py`'s viewer; the
`--view` of a solved throw (`src.traj_opt`) simply loops its rollout. See
[MuJoCo's viewer documentation](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer).

