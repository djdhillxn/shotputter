# Config files 
<!-- : [//]: # build a pose, inspect it, then run its motion -->

We can change starting position, joint targets, phase timings, control gains, optimizer settings,
and more, through our own JSON config.
For the Unitree H1-2 robot, we have the following figure describing the major joint
positions.
<!-- ## The Joints -->

<!-- ![Project Screenshot](./../assets/unitree_h1_2_joints.png) -->

<p align="center">
<img src="./../assets/unitree_h1_2_joints.png" width="50%"/>
</p>

Source: <https://support.unitree.com/home/en/H1_developer/About_H1-2>

<!-- # Pose file guide -->
We describe here the way we write the keyframe configuration that we give 
input as our human prior before we do our trajectory optimization runs.
The keyframes or poses that we develop lie in the `configs/experiments` folder.

<!-- How to write a keyframe/pose file in `configs/experiments/`.  -->
<!-- Short on purpose; the older `README.md` here is out of date. -->

## The World with the Throwing Arena

| | |
|---|---|
| x | toward the sector (forward). Ring centre at x = 0; stop board at x = +1.0675 m |
| y | to the left when facing the sector |
| z | up; the floor is z = 0 |
| heading | angle in the floor plane, in degrees. 0° = toes toward the sector; + = counter-clockwise (toward +y). −90° = toes pointing right (−y) |

<!-- ## 5. What belongs in XML, Python, URDF, and meshes? -->
<!-- ## The Throwing Arena -->
Joint angles are in radians, as in the robot's URDF and the Waypoint Explorer.
Let us look at how the throwing arena looks like.

<p align="center">
<img src="./../docs/shotput_arena_layout.svg" alt="Alt Text" width="80%"/>
</p>
 <!-- height="100" /> -->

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
| `<equality><weld>` | Relative-pose attachment | Optional pelvis support only |
| `<sensor>` | Model measurements | Observations; code also reads simulator state directly |
| `<visual>`, lights, materials | Appearance/render settings | Improve inspection images |

We refer to the [XML readthedocs](https://mujoco.readthedocs.io/en/stable/XMLreference.html) by MuJoCo
while defines these elements and contact-filter bitmasks.
We obtain the following details for our scene.
<!-- [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) -->
- The shot is a free body. All palm/finger and robot collision meshes accept shot contact; collisions remain enabled after separation. Visual duplicates remain non-colliding.
- `right_hand_site` is a nominal initialization/kinematics reference. Reset fits a nearby collision-free center against every robot surface; impossible poses raise an error. A feasible placement does not guarantee a stable grasp.
- `pelvis_support_weld` is resolved by name and is enabled only for the supported experiment. No equality constraint holds the shot.
- A release time commands an 80 ms finger-opening motion. `release_time_s` in results is measured separation; early separation is `grip_loss`, even when `run.release_shot` is false.
- Each physics step is checked against a 1 mm penetration limit. Difficult impacts retry using smaller physical steps. An unresolved violation pauses/rejects the run without displaying or scoring the failed state. See [contact tolerances](../README.md#numerical-tolerance-and-failure-handling).
- The elbow's ±18 N·m and shoulder-pitch's ±40 N·m are **configured model bounds**. Clipping enforces them. Changing bounds changes the robot under evaluation. URDF velocity limits are audited but not enforced by a velocity-limiting controller.
- The dynamics and ballistics code reads the shot's mass and radius and gravity from the loaded model. `src/shot.py` rejects a shot that breaks the rules (7.26 kg, 110–130 mm diameter).

`assets/h1_2_description/*.urdf` describes structure and limits for inspection/interchange; it does not execute this controller. STL meshes supply shapes referenced by the XML. Keep the asset directory with the project.

Audit the actual scene separately from the existing robot-only audit:

```bash
python inspect_h1.py --xml assets/h1_2_shotput_scene.xml \
  --save-json docs/runs/scene_audit.json
```

<!-- `shotputter_on_webots/worlds/TheThrowingCircle.wbt` is a separate early arena without a running H1-2 shot-put controller. These commands do not launch it. The course brief in `cs580_final_project.pdf` names Webots as the default; settle the MuJoCo platform choice with the instructor early if that has not already been arranged. -->

<!-- above is the description of the world for the throwing arena which we previouysly had the main readme file but now we detail it here -->

## A minimal file

```json
{
  "extends": "../keyframe_base.json",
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

`keyframe_base.json` supplies everything else (run length, camera, balance tuning). A file
only states what differs from it. Joints you leave out of the first posture take the old
baseline pose's value (not zero), so list every joint you care about.

## `start_pose`: where the robot stands at t = 0

The robot is placed by **one planted foot**: that sole is put flat on the floor at the
given point and heading, and the rest of the body follows from the joint angles of
waypoint 1. There is no separate pelvis position: it is whatever the legs make it.

| Key | Meaning | Default (keyframe_base) |
|---|---|---|
| `planted_foot` | `"right"` or `"left"`: the foot placed flat on the floor. (`"none"` = old pelvis placement, below) | `"right"` |
| `planted_foot_xy_m` | `[x, y]` of that foot on the floor (its ankle point), m | `[-0.28, -0.15]` |
| `planted_foot_heading_deg` | which way that foot's toes point | `-90.0` |
| `other_foot` | `"free"`: wherever the joint angles put it (may hover or dip into the floor). `"toe"`: its ankle pitch is bent until the toe just touches the floor, heel up (the closest such angle to the one you gave) | `"free"` |
| `raise_m` | lift the whole robot by this much (m), e.g. to start a few mm above the floor | `0.0` |
| `holding_shot` | `true`: the shot is in the right hand. `false`: no shot in the hand (a pose after the throw, e.g. the finish): the balance solve balances the robot alone and leaves the arm as posed, and the simulator leaves the shot on the floor out in the sector | `true` |

With `balance_solve.on`, both feet end flat, so `other_foot` is not used.

### Old pelvis placement (`planted_foot: "none"`, glide-era configs only)

| Key | Meaning |
|---|---|
| `parameters.initial_pelvis_x_m` | pelvis x (m); stays in `parameters` because the glide optimiser tunes it |
| `start_pose.pelvis_placement.y_m` | pelvis y (m) |
| `start_pose.pelvis_placement.heading_deg` | pelvis heading |
| `start_pose.pelvis_placement.lower_onto` | then lower the robot until this foot touches: `auto`, `lowest`, `left`, `right`, `none` |

These keys do nothing when a foot is planted.

## `balance_solve`: settle the start pose so it can stand

Off unless you turn it on. When on, the solver (`src/stance.py`) moves the **legs, the
base and the throwing arm** as little as it can from your pose until both soles are flat,
the centre of mass is over the chosen weight split and the shot rests palm-up. The planted
foot may move too (by 10 cm for the standing technique's start). The result is written back as each waypoint's `solved.posture`.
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

## `waypoints`

Each waypoint is a pose the robot moves to. Only the first one is needed for a keyframe file.

| Key | Meaning |
|---|---|
| `name` | label |
| `hold_duration_s` / `transition_duration_s` / `duration_s` | all three mean the same thing: seconds from the previous waypoint to this one (the first waypoint is held this long) |
| `posture` | `{joint_name: radians}`; joints left out keep the previous waypoint's value |
| `support_ratio` | share of weight on the left foot at this waypoint (same meaning as `left_foot_weight`); omit for automatic |
| `feet_planted` | `true`: move here with both feet kept on the floor, solved by the balance solver (needs `balance_solve.on`) |
| `feet` | with `feet_planted`: move a foot relative to the start stance, e.g. `{"right": {"turn_deg": 45, "heel_deg": 15}}` (`heel_deg` = heel up, on the toe; `toe_deg` = toe up, on the heel; 0 to 30) |
| `velocity`, `acceleration` | optional joint rates at this waypoint, `{joint: rad/s}` / `{joint: rad/s²}` |
| `solved` | **written by the code, do not edit.** All 51 joint angles the robot actually targets here (`posture`), and for balance-solved waypoints the pelvis pose and foot headings. Rewritten on every `run_shotput.py` run |

## Other sections you may meet

| Key | Meaning |
|---|---|
| `extends` | parent file; this file only overrides what it states |
| `run` | viewer/run options: `duration_s`, `speed`, `paused`, `release_shot` (let go of the shot), `camera_azimuth_deg` (relative to the start heading) |
| `controller.balance.neutral_forward_offset_m` | balance controller tuning: how far ahead of the feet (along the facing direction) it holds the centre of mass. 0 in `keyframe_base.json`, 0.035 for the old configs |
| `parameters`, `postures`, `optimizer` | the old glide/throw baseline; not used by keyframe files |

## The keyframe files

| File | Pose |
|---|---|
| `the_pilot.json` | the balanced start, copied from waypoint 1 of `the_standing_technique.json` after the balance solve |
| `the_one_after_the_initial_stance.json` | turned toward the sector, weight on the left foot, right foot on its toe |
| `the_release_position.json` | the instant before the shot leaves the hand |
| `the_standing_technique.json` | the full working sequence: start stance, solved turn, drafts |

Only `the_pilot` is a pose the robot holds at rest, so it must stand and keep the
shot in the hand. `the_one_after_the_initial_stance` and `the_release_position` are
snapshots of a pose passed through in motion (with real velocities and accelerations),
so when one is simulated on its own the shot may fall from the hand: that is expected,
not a fault of the pose.

The old `initial_base` / `stance` keys are no longer read: every config in the repository
now uses `start_pose` / `balance_solve`, and a file with the old keys fails validation.


<!-- ABOVE ARE THE CONTENTS FROM THE POSE GUIDE -->
<!-- THIS IS WHERE THE OLD CONFIGS README FILE STARTS -->



### Interactive Waypoint Explorer
To inspect, visualize, and edit trajectory waypoints (such as `the_standing_technique.json`) through an interactive visual matrix:
```bash
python waypoint_explorer.py
```
This serves a standalone browser visualizer at `http://localhost:8050/waypoint_explorer.html` (with a pure white background, color-coded positive/zero/negative values, change-detection badges, inline angle/stepper editors, and 1-click direct saving to `configs/experiments/`).
You can also open [waypoint_explorer.html](../waypoint_explorer.html) directly in any browser.

We also follow other artices/websitres for more reference such as follows.
- <https://www.docs.quadruped.de/projects/h1/html/h1-2_overview.html>
- <https://marketing.unitree.com/article/en/H1-2/User_Manual.html>

<!-- ## Start with your own pose file -->
## BYOP: Bring your own pose
In the main readme one can find detailed section describing the standing technique. Let's talk 
about what we can do to modify it.

Copy the editable example into the same directory, so its relative parent path still works:

```bash
cp -n configs/experiments/pose_lab.json configs/experiments/my_pose.json
mjpython run_shotput.py --config configs/experiments/my_pose.json --preview
```

Edit `my_pose.json`, then close and rerun the viewer to load your changes. `--preview` opens at **t=0, paused, with the shot attached**. Use the mouse to inspect the body and hand. Press **P** to simulate a hold under physics; **R** restores the initial pose and pauses. Preview holds the initial joint reference and prevents throwing.

Here is the shape of a small custom file saved in `configs/experiments/`:

```json
{
  "extends": "../experiments/full_body.json",
  "description": "My first crouch experiment",
  "parameters": {
    "initial_pelvis_x_m": 0.15
  },
  "start_pose": {
    "pelvis_placement": {
      "y_m": 0.0,
      "heading_deg": 0.0,
      "lower_onto": "lowest"
    },
    "raise_m": 0.0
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

Reset fits the shot near the hand site without intersecting any robot collision surface. Impossible starting poses are rejected. You do not enter ball coordinates separately. After reset only MuJoCo contact and gravity move the shot; see [the contact model](../README.md#the-shot).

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
| `on` | Off by default, so existing configs are unchanged. `the_standing_technique.json` turns it on. |
| `left_foot_weight` | Fraction of body weight on the **left** foot (0 = all on the right/back foot). The CoM is placed on that point between the sole centres. Same meaning as a waypoint `support_ratio`. |
| `foot_spacing_scale` | Scales the distance between the feet relative to the prior (1.0 keeps the prior's foot spacing). |
| `shot_in_palm` | Also adjust the right shoulder/elbow/wrist so the palm faces up, the ball clears the body, and every arm joint's static load stays under 60% of its actuator limit. Without this the ball rolls off any non-palm-up hand. |
| `leg_joint_margin_rad` | Leg joints stay at least this far inside their limits. |

What it changes: the floating base, the 12 leg joints (both soles flat on z = 0, foot yaw and placement near the prior), and, with `shot_in_palm`, the right arm. Torso, left arm and fingers stay at the prior. Later waypoints that inherited a joint from waypoint 0 inherit the solved value; joints a waypoint sets explicitly are kept. The left-foot toe brace (`start_pose.other_foot: "toe"`) is skipped, since both feet end flat. While holding the initial pose the controller's balance loop holds the solved CoM.

Print what the solve changed, joint by joint:

```bash
python -m src.stance configs/experiments/the_standing_technique.json
```

![Human prior vs stance solve](../docs/stance_solve/prior_vs_stance.png)

### Moving after the stance: `feet_planted` and `feet`

Mark a waypoint `"feet_planted": true` (the explorer's **Planted** pill) and, with the stance solve on, the controller plans a contact-consistent move into it. H1-2's sole is one rigid plate, so a foot that is not flat rests on an edge: its front (toe) edge with the heel lifted, or its back (heel) edge with the toe lifted. That edge is the foot's pivot and stays where the stance put it. An optional `feet` entry moves a foot relative to the stance:

```json
"feet": {"left": {"turn_deg": 40, "toe_deg": 8}, "right": {"turn_deg": 25, "heel_deg": 10}}
```

`turn_deg` turns the foot about its pivot edge (+ = toward the sector from a sideways start). `toe_deg` lifts the toe, so the foot stands on its heel edge; `heel_deg` lifts the heel, so it stands on its toe edge (0 = flat). A foot that is ever given `toe_deg` pivots on its heel for the whole motion, so it can't use both. Keys left out keep the previous waypoint's value. The waypoint's `support_ratio` is the left-foot weight share its pose is solved for.

`python -m src.stance ... --write-turn` also writes a read-only `"solved"` entry into each generated waypoint: the solved world yaw of the pelvis, chest and both feet, and the weight share. The explorer shows these in each waypoint header; a waypoint that was never solved shows "—", and editing a joint clears the stale values. The controller ignores `solved`.

Straight joint interpolation cannot do this: with two feet on the floor the legs form a closed chain, and between two valid poses the feet drift, tilt or dig in. Instead, reset solves balanced in-between poses (`StanceSolver.contact_path`): feet on their contact targets, the shot cradled, the pelvis following the target pose's yaw, and every leg/torso joint's static torque within its cap. The robot follows them on a spline with minimum-jerk timing; the feedforward puts each foot's load at its real support point (mid-sole, or the toe edge with the heel up), and the balance loop tracks the planned CoM through each foot in proportion to its load. The waypoint's joints are projected onto its contacts, so editing them in the explorer keeps the feet consistent. Planning takes a few seconds at reset (skipped for `--hold` / `--preview`).

These poses are balanced *at rest*, so keep moves slow: shifting the CoM quickly moves the centre of pressure the opposite way first and can unload a foot. Putting a foot onto an edge moves that foot's load point (the heel edge is ~13 cm behind mid-sole), so the CoM target moves too. That is why the toe-up phases take 2.5–3 s: faster, and the moving CoM briefly saturates the other foot's ankle.

### The turn to the sector (`turn_*` waypoints)

`the_standing_technique.json` turns from the start stance toward the sector and stops at rest, holding the shot. First the left foot turns, then the right, each on its heel:

| Phase | Time | Left-foot weight | Feet | Pelvis / chest yaw (solved) |
| --- | --- | --- | --- | --- |
| start (waypoint 0) | 1.0 s hold | 15% | both flat: left -113, right -122 deg | -98 / -131 deg |
| `turn_left_load` | 2.5 s | 45% | flat | -98 / -125 |
| `turn_left_toe_up` | 2.5 s | 45% | left toe up 8 deg, on its heel | -98 / -125 |
| `turn_left_turn` | 2.5 s | 45% | left turned 40 deg on its heel (-73) | -90 / -109 |
| `turn_left_toe_down` | 1.0 s | 45% | left flat | -90 / -110 |
| `turn_right_toe_up` | 3.0 s | 45% | right toe up 8 deg, on its heel | -92 / -110 |
| `turn_right_turn` | 3.0 s | 45% | right turned 30 deg on its heel (-92) | -91 / -32 |
| `turn_right_toe_down` | 1.5 s | 55% | right flat | -72 / -11 |
| `turn_settle` | 2.5 s | 50% | both flat | -72 / -12 |
| `turn_rest` | 100 s hold | 50% | both flat | |

In full physics (`tests/test_stance_solve.py`) the robot ends with the pelvis at -74 deg (24 deg more open than the start), the chest at -15 deg, feet at -75 / -93 deg, at rest at 51% / 49%, with the shot in the hand. No actuator saturates: the peaks are the right elbow at 90% and the left ankle pitch at 81%. The heels drift ~2 cm (left) and ~1 cm (right) over the whole turn: the heel edge is a 10 cm line rather than a point, so turning on it scrubs its ends.

Why it is done this way, all from the real H1-2 limits:
- **The left foot can't turn while it is unloaded.** In the wide start stance the straight left leg leans in toward the hips, so the left ankle roll (±15 deg) is already at its limit. Turning that toe toward the sector needs more roll. Putting ~45% of the weight on the left foot brings the hips over it and frees the ankle; below ~30% it can't turn at all.
- **Feet turn on the heel, not the toe.** A loaded flat foot can't twist (friction), so a foot turns on an edge. The heel edge sits ~8 cm behind the ankle, against ~17 cm for the toe edge, so standing on it costs the 60 Nm ankle about half the torque: the right ankle peaks near 50% of its limit, against 65% on the toe. Lifting the toe also moves the ankle away from its pitch limit instead of toward it.
- **Turning the left foot is what lets the hips open.** With the left foot fixed, the left hip yaw (±24.6 deg) sat at its limit and the pelvis opened only ~14 deg. Turning the left foot frees it, and the pelvis opens ~26 deg.
- **The trunk stays within 25 deg of vertical** (`TRUNK_TILT_CAP_DEG`), and the torso joint turns the chest the rest of the way to the sector.

Margins: both ankle rolls finish near their joint limits (the stance is wide), and the trunk ends at about the 25 deg tilt cap.

![The turn to the sector](../docs/stance_solve/standing_turn_sequence.png)

The picture is rendered from a physics rollout; the bottom row shows the soles from above (faded = standing on an edge, dot = heel pivot, arrow = where the pelvis faces).

Regenerate after changing waypoint 0 (replaces the `turn_*` waypoints, keeps every other waypoint; the phases are `TURN_PHASES` in `src/stance.py`):

```bash
python -m src.stance configs/experiments/the_standing_technique.json --write-turn
```

## Three ways to inspect the same file

| Goal | Command / config setting | What happens |
| --- | --- | --- |
| Inspect the exact starting geometry | `--preview` | Opens paused at t=0; P runs a physical hold |
| Save starting-pose pictures | `--preview --headless` | Saves t=0 body/hand images; no duration-long simulation |
| Test whether the pose holds up | `--hold --headless --duration 5` | Runs physics with the initial reference and shot held |
| Watch the configured movement | Omit `--preview` and `--hold` | Runs initial → power → release → recovery according to the mode |
| Move through poses without commanding finger opening | Set `run.release_shot` to `false` | Motion and contacts continue; an unsupported shot can still slip |

```bash
# Save initial geometry and a hand close-up.
python run_shotput.py --config configs/experiments/my_pose.json \
  --preview --headless --output-dir docs/runs/my_pose_picture_001

# Let gravity and the controller test the pose. This can reveal an unstable pose.
python run_shotput.py --config configs/experiments/my_pose.json \
  --hold --headless --duration 5 --render \
  --output-dir docs/runs/my_pose_hold_001

# Run the file's normal trajectory in the viewer.
mjpython run_shotput.py --config configs/experiments/my_pose.json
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
│   ├── the_standing_technique.json independent standing delivery technique
│   ├── glide.json                 original glide-inspired baseline
│   ├── optimized_glide.json       preserved optimized preset
│   ├── pose_lab.json              starting-pose exploration
│   └── slow_transition.json       four-pose motion with ball release disabled
├── controller/default.json        named joint gains, fixed poses, balance tuning, diagnostics, shot contact
└── optimizer/glide_search.json    bounds, seeds, steps, order, objective, search durations
```

| Section in an experiment | What to change |
| --- | --- |
| `parameters` | Existing scalar trajectory knobs: starting x, squat depth, arm angles, phase durations, release fraction, recovery duration |
| `start_pose` | Starting y/yaw, vertical offset, and which foot controls floor alignment |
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

Use [experiments/slow_transition.json](experiments/slow_transition.json) to see the four targets and timings together:

```bash
mjpython run_shotput.py --config configs/experiments/slow_transition.json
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
- `start_pose.pelvis_placement.y_m` translates it along world y.
- `start_pose.pelvis_placement.heading_deg` rotates the initial base around world z.
- `start_pose.pelvis_placement.lower_onto` can be `auto`, `left`, `right`, `lowest`, or `none`.
- `auto` preserves the historical rule: right foot for glide modes, left otherwise.
- `lowest` places the lowest vertex of either foot on the floor; the other foot may remain raised.
- `start_pose.raise_m` is added after that alignment. Positive lifts the robot; negative lowers it into the floor. With `none`, the offset is relative to the XML base height.

Yaw changes the geometric initial orientation; it does not automatically retarget the controller's world-axis balance/throw logic. Use previews to inspect new headings before designing their dynamic control.

`run.camera_azimuth_deg` sets the viewing angle relative to the initial body
heading. Changing it rotates the camera; changing `start_pose.pelvis_placement.heading_deg`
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

Physical masses, joint axes/limits, friction, geometry, grip offset, and timestep belong in XML. The ballistics and dynamics code reads the shot's mass and radius and gravity from it. Mathematical interpolation coefficients, array indexing, and visual formatting remain in Python. Experiment and controller tuning numbers have moved to config files.

## Preservation and validation

The migration retains all six original parameter sets, including the optimized preset, all controller gain/pose values, and every search seed/bound/step. Full trajectories and keyframes for all six modes matched their pre-migration arrays exactly. An eight-evaluation search reproduced the original evaluation history and results. Existing archived artifacts were checked for changes. See [the migration verification report](../docs/configuration_migration.json) for the exact comparison counts and starter-example measurements.

Validation reports unknown fields/joints, duplicate JSON keys, inheritance cycles, nonfinite numbers, invalid timing, and explicit joint targets outside model limits. It does not certify that a reachable pose balances or that a motion is a legal shot put.

```bash
python -m unittest discover -s tests -v
```

## Complete experiments catalog and runner guide

Below is the complete reference table of every configuration file available in `configs/`, including the core baselines, the diagnostic controls, the motion templates, and the interactive pose laboratories.

Run these commands from `580/shotputter` with the `shotputter` conda environment active.
On macOS:
- Use **`mjpython`** for interactive viewer playback (`P` to play/pause, `N` for single step, `G` for checkpoint, `R` to reset).
- Use **`python`** for `--headless` physics rollouts, quantitative metrics, and saved telemetry plots.

### Experiment matrix

| Preset / Name | Config file | Physical condition & mechanics | Key metric / Focus | Primary interactive viewer command |
| :--- | :--- | :--- | :--- | :--- |
| **Balance Hold** | [`experiments/balance.json`](experiments/balance.json) | Stationary 2-foot standing hold at $x=0.0$; palm-up contact grip; finger opening disabled | Static balance stability, CoP location, gravity torque compensation | `mjpython run_shotput.py --config configs/experiments/balance.json --paused` |
| **Pelvis Supported** | [`experiments/pelvis_supported.json`](experiments/pelvis_supported.json) | Floating base fixed to world origin via weld equality constraint; arms and legs drive free | Upper-body thrust and release mechanics without balance constraints | `mjpython run_shotput.py --config configs/experiments/pelvis_supported.json --paused` |
| **Arm-Only Throw** | [`experiments/arm_only.json`](experiments/arm_only.json) | Lower body locked in crouch; torso yaw and right arm extend (`push_duration_s: 0.32`, `release_fraction: 0.65`) | Arm and torso velocity contribution in isolation ($\approx 2.04\text{ m/s}$, $1.12\text{ m}$ flight) | `mjpython run_shotput.py --config configs/experiments/arm_only.json --paused --speed 0.5` |
| **Full-Body Standing** | [`experiments/full_body.json`](experiments/full_body.json) | Standing throw starting at front of circle ($x=0.72\text{ m}$); legs extend synchronously with torso and arm | Full-body standing throw without approach ($\approx 2.53\text{ m/s}$, $1.52\text{ m}$ flight) | `mjpython run_shotput.py --config configs/experiments/full_body.json --paused --speed 0.25` |
| **Glide Baseline** | [`experiments/glide.json`](experiments/glide.json) | Unoptimized approach: settle ($0.35\text{ s}$) $\rightarrow$ crouch shift ($0.28\text{ s}$) $\rightarrow$ push ($0.36\text{ s}$) $\rightarrow$ release $\rightarrow$ recovery | Benchmark approach baseline ($\approx 2.77\text{ m/s}$, $1.75\text{ m}$ flight, $2.95\text{ m}$ from center) | `mjpython run_shotput.py --config configs/experiments/glide.json --paused --speed 0.25` |
| **Optimized Glide** | [`experiments/optimized_glide.json`](experiments/optimized_glide.json) | Preserved 12-parameter optimized preset starting at $x=0.84\text{ m}$, deeper ankle/hip bend, timed release at fraction $0.825$ | Peak performance baseline ($\approx 3.01\text{ m/s}$, $1.89\text{ m}$ flight, $3.35\text{ m}$ from center) | `mjpython run_shotput.py --config configs/experiments/optimized_glide.json --paused --speed 0.25` |
| **The Standing Technique** | [`experiments/the_standing_technique.json`](experiments/the_standing_technique.json) | Two-foot sideways stance facing $-y$ transitioning to turned power position facing $+x$ | Athletic delivery turn (hip yaw, knee drive, torso yaw $+45^\circ$, arm transition) | `mjpython run_shotput.py --config configs/experiments/the_standing_technique.json --paused` |
| **Pose Laboratory** | [`experiments/pose_lab.json`](experiments/pose_lab.json) | Interactive sandbox with symmetric knee flexion ($0.64\text{ rad}$) and upright torso; opens paused at $t=0$ | Test and preview custom initial joint angles and base placements | `mjpython run_shotput.py --config configs/experiments/pose_lab.json --preview` |
| **Slow 4-Pose Motion** | [`experiments/slow_transition.json`](experiments/slow_transition.json) | 4-second motion through 4 keyframes (initial $\rightarrow$ power $\rightarrow$ release $\rightarrow$ recovery); finger opening disabled; contacts determine retention | Watch full-body trajectory transitions and CoM shift under physics | `mjpython run_shotput.py --config configs/experiments/slow_transition.json` |

---

### Command quick-reference by task

#### 1. Inspecting starting poses (Interactive preview)
Open paused at $t=0$ with the shot initialized without overlap near the hand. Use the mouse to rotate, pan, and inspect joint angles:
```bash
# The standing technique setup (facing -y)
mjpython run_shotput.py --config configs/experiments/the_standing_technique.json --preview

# Editable pose sandbox
mjpython run_shotput.py --config configs/experiments/pose_lab.json --preview
```

#### 2. Testing static balance under physics (5-second hold)
Let gravity and joint feedback act without releasing the shot to see if the pose balances or falls:
```bash
# Interactive viewer hold (press P to unpause and watch)
mjpython run_shotput.py --config configs/experiments/balance.json --paused

# Headless hold evaluation with saved telemetry and GRF diagnostics
python run_shotput.py --config configs/experiments/the_standing_technique.json \
  --hold --headless --duration 5.0 --output-dir docs/runs/standing_hold_001
```

#### 3. Observing movement sequences with shot held (Safe motion)
Run a smooth multi-phase transition across 4 keyframe postures without detaching the shot:
```bash
# Slow motion playback (0.25x speed)
mjpython run_shotput.py --config configs/experiments/slow_transition.json

# Step directly to checkpoints by pressing 'G' in the viewer
```

#### 4. Executing the throwing baselines
Simulate the full shot put release and free flight down the sector:
```bash
# Watch the standing put at 0.25x speed
mjpython run_shotput.py --config configs/experiments/full_body.json --paused --speed 0.25

# Watch the unoptimized glide baseline
mjpython run_shotput.py --config configs/experiments/glide.json --paused --speed 0.25

# Skip directly to delivery push start (t = 0.63 s)
mjpython run_shotput.py --config configs/experiments/glide.json --start-time 0.63 --paused

# Watch the saved optimized preset
mjpython run_shotput.py --config configs/experiments/optimized_glide.json --paused --speed 0.25
```

#### 5. Measuring performance and exporting diagnostic figures (Headless)
Run reproducible rollouts that save `metrics.json`, `telemetry.npz`, and `motion_diagnostics.png`:
```bash
# Measure unoptimized glide and save body/hand snapshots
python run_shotput.py --config configs/experiments/glide.json \
  --headless --render --output-dir docs/runs/glide_walkthrough_001

# Run a fresh 35-evaluation parameter search starting from glide.json
python run_shotput.py --config configs/experiments/glide.json \
  --headless --optimize --max-evals 35 --output-dir docs/runs/search_001

# Full 6-mode comparison suite with figures and JSON summary
python run_shotput.py --headless --mode compare --max-evals 35 --render \
  --output-dir docs/runs/comparison_suite_001
```

#### 6. Handy viewer shortcuts (While inside `mjpython`)

<!-- | Key | Action | -->

**`P`** for Playing / Pausing physics simulation,
**`N`** to advance physics by one timestep ($0.002\text{ s}$).
**`F`** advances physics by approximately $0.05\text{ s}$.
**`G`** allows for jumping to the next inspection phase checkpoint.
Finally, we have **`R`** to reset simulation to $t=0$ initial posture and pause. **`Esc`** is to exit the MuJoCo viewer.

