# Shot-Putting Humanoid 
<!-- Algirht....so what do we got here... -->
<!-- understand the baseline, then build a glide -->
We simulate a Unitree H1-2 humanoid robot to put a 7.26 kg shot in MuJoCo. 

<!-- **It is a useful starting point:**  -->

<!-- the model loads, the robot can hold the shot and remain standing, release does not assign an artificial launch velocity, and the code records measurements for comparing controllers. 
The next major task is actual glide footwork.

**The existing `glide` modes are crouch/weight-shift/extension baselines.** Both legs receive almost identical targets, 
there is no planned swing-foot path or touchdown sequence, 
and all joints share the same push timing. Develop the movement before spending much more time optimizing its current parameters.

This guide uses your **second, glide-specific transcript** as the movement reference. The earlier transcript is excluded. The roadmap distinguishes existing features from proposed development. -->

<!-- The shot now uses physical hand/robot contact throughout. The default is **7.26 kg, 110 mm diameter**, with a palm-up starting grip. There is no ball-to-wrist weld. Read [the contact model and validation notes](docs/shot_contact.md) before interpreting old distance results: previous reports used a welded ball and are historical. -->

## The Setup

<!-- From `hwlatexspace`, create the environment once and activate it: -->
For the code, we have,
```bash
git clone https://github.com/djdhillxn/shotputter
cd shotputter
conda env create --file environment.yml
conda activate shotputter
```
where `environment.yml` installs packages from `requirements.txt`, 
in a new conda environment `shotputter` which is what we use to run
commands from the project root directory.
<!-- `environment.yml` installs the pinned packages from `requirements.txt`.
All commands below run from this folder with the environment active. -->

<!-- describing the machine and throwing arena. -->
## The Standing Technique

This technique, the standing technique, will be our baseline. 
It is a sideway stance with the humanoid's right hand holding the shot against its neck
and the left hand stretching as far as it can, parallel to the ground toward the sector, 
which is also 
how the right hand's upper arm link does. We write this by describing multiple keyframes as
in the follwoing table.

<!-- ## The keyframe files -->

| Config file | Pose description |
|---|---|
| `the_pilot.json` | the balanced start, copied from waypoint 1 of `the_standing_technique.json` after the balance solve |
| `the_one_after_the_initial_stance.json` | turned toward the sector, weight on the left foot, right foot on its toe |
| `the_release_position.json` | the instant before the shot leaves the hand |
| `the_final_resting_one.json` | the one where we chill after throwing | 
<!-- | `the_standing_technique.json` | the full working sequence: start stance, solved turn, drafts | -->

Only `the_pilot` is a pose the robot holds at rest, so it must stand and keep the
shot in the hand. `the_one_after_the_initial_stance` and `the_release_position` are
snapshots of a pose passed through in motion (with real velocities and accelerations),
so when one is simulated on its own the shot may fall from the hand: that is expected,
not a fault of the pose.
<!-- The old `initial_base` / `stance` keys are no longer read.  -->
<!-- Every config in the repository now uses `start_pose` / `balance_solve`,  -->
<!-- and a file with the old keys fails validation. -->

<!-- [configs/experiments/the_standing_technique.json](configs/experiments/the_standing_technique.json).  -->
We run this using the following command:

<!-- [the_standing_technique.json](configs/experiments/the_standing_technique.json) is the simple
two-foot starting stance: torso untwisted, body facing world −y (sideways to
the +x throwing sector), right upper arm roughly level with the shot beside
the neck, and the left arm extended roughly horizontally toward the sector. -->

```bash
mjpython run_shotput.py --config configs/experiments/the_standing_technique.json --preview
```
<!-- or use --paused as the parameter instead of preview to start the robot demonstration at your own pace -->

It opens paused for inspection and tweaking. Edit the first waypoint's `posture` for the
joint angles and `start_pose.planted_foot_heading_deg` for body heading. The initial
view shows the face turned toward the right; `run.camera_azimuth_deg` adjusts
the view independently of the pose. This config holds the shot and has no
throwing sequence. [See the saved body/hand preview](docs/standing_sideways_preview/phases/phase_sequence.png).

<!-- ## The Prior Inputs -->

We make use of the helpful visualizer
<https://guillaumemingant.github.io/ERMINE-Robot_Viewer/>,
to set prior values for our robot for key positions like the initial stance, the release position,
and several intermediate positions.

<p align="center">
<img src="./assets/the_keyframes/the_initial_stance.png" width="48%"/>
<img src="./assets/the_keyframes/the_one_after_the_initial_stance_but_more_square_scaled_which_is_good_for_us.png" width="44%"/>
</p>

<p align="center">
<img src="./assets/the_keyframes/the_release_position.png" width="48%"/>
<img src="./assets/the_keyframes/the_final_resting_one.png" width="47.3%"/>
</p>


<!-- ## The joints  -->
## The Humanoid, the Shot, and the Throwing Arena

### The H1-2's joints

<!-- : [//]: # build a pose, inspect it, then run its motion -->

We can change starting position, joint targets, phase timings, control gains, optimizer settings,
and more, through our own JSON config.
For the Unitree H1-2 robot, we have the following figure describing the major joint
positions.
<!-- ## The Joints -->

<!-- ![Project Screenshot](./../assets/unitree_h1_2_joints.png) -->

<p align="center">
<img src="./assets/unitree_h1_2_joints.png" width="50%"/>
</p>

Source: <https://support.unitree.com/home/en/H1_developer/About_H1-2>

<!-- # Pose file guide -->
We describe here the way we write the keyframe configuration that we give 
input as our human prior before we do our trajectory optimization runs.
The keyframes or poses that we develop lie in the `configs/experiments` folder.

<!-- #### Joint arrays and coordinates -->

<!-- For a labeled side-view diagram and a worked example of `solve_planar_leg_ik()`, -->
<!-- see [the planar leg IK explainer](docs/planar_leg_ik.md). -->


| Actuator indices | Joints |
| --- | --- |
| 0–5 | Left hip yaw/pitch/roll, knee, ankle pitch/roll |
| 6–11 | Right hip yaw/pitch/roll, knee, ankle pitch/roll |
| 12 | Torso yaw |
| 13–19 | Left shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw |
| 20–26 | Right shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw |
| 27–38 / 39–50 | Left / right fingers |

For example, `q_cocked[3]` is the left-knee target and `[9]` the right-knee target. These indices refer to **actuator-order arrays**, not raw `data.qpos`. Use `act_qpos_adr` and `act_dof_adr` for simulation addresses. The scene has **65 position coordinates, 63 velocity coordinates, 51 actuators**. Robot and ball each have a floating base; a quaternion uses four coordinates for three rotational degrees of freedom. The 51 count is actuated joints, not all generalized motion.



<!-- How to write a keyframe/pose file in `configs/experiments/`.  -->
<!-- Short on purpose; the older `README.md` here is out of date. -->

### The shot

<!-- # Shot/hand contact model -->
The scene uses a **7.26 kg shot with 110 mm diameter** (55 mm radius). World
Athletics TR33.5 permits outdoor 7.260 kg shots from **110 to 130 mm** diameter;
there are not just two allowed sizes. The smaller regulation diameter is used
here. The equivalent uniform-sphere rotational inertia is
`I = 2/5 m r² = 0.0087846 kg m²` about each axis. Equivalent bulk density is
approximately 10,417 kg/m³; the gold rendering material is cosmetic, not a claim
that the ball is solid brass. A real layered implement may have different inertia.
Source: [World Athletics technical rules, TR33.4–33.5](https://worldathletics.org/download/download?filename=9bc01db7-f30e-4929-8888-c3db9016f3ed.pdf&urlslug=C1.1+%26+C2.1+-+Competition+Rules+%26+Technical+Rules).


<!-- ## The Humanoid's URDF -->

For programmatically defining the forward kinematics, the shot, 
the shotput arena, and more, we follow the Unifed Robot Description Format (URDF)
by developing the XML file
[assets/h1_2_shotput_scene.xml](assets/h1_2_shotput_scene.xml). 

After having seen a demonstration of the standing technique, we want to first provide an overview of the humanoid bot that we, Unitree H1-2, so as to 
then describe the latter techniques that we have try that require knowledge of the joints and more of the robot.

```bash
python inspect_h1.py 
```
This summary overview markdown file [h1_2_summary.md](docs/h1_2_summary.md) is created using above script having details we obtain from MuJoCo H1-2 model for body mass, inertia, the 51 joints and their corresponding actuator limits, velocity bounds, and some commnets.
This script also creates the file [h1_2_model_audit.json](docs/h1_2_model_audit.json) that rigorously details about every aspect of the robot.

We describe in rigorous detail about the humanoid and its joints here in the 
[configs/README.md](configs/README.md).

<!-- | [inspect_h1.py](inspect_h1.py) | Model/actuator audit and URDF comparison | Investigate limits, masses, axes, indexing | -->


### The World with the Throwing Arena

World **+x** points toward the sector, **+z** upward, and **+y** is the robot's left when in 
a initial forward-facing pose. Positions use meters; angles radians; torques N·m.


| Axis | Desc |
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
<img src="./docs/shotput_arena_layout.svg" alt="Alt Text" width="80%"/>
</p>
 <!-- height="100" /> -->


## Maximizing our throw distance using trajectory optimization

The keyframes are priors, not a motion: followed directly, the shot slides off the palm, the
right ankle and elbow would need over twice their torque, and the release pose cannot balance.
[src/traj_opt.py](src/traj_opt.py) turns them into a physically consistent
throw by whole-body trajectory optimization, solved with IPOPT on MuJoCo's own model of the
robot (no second model). It chooses the whole motion, its timing, the floor and hand forces,
and the release, so that the shot lands as far past the rim as possible:

```text
variables   x_k   pelvis position and yaw/pitch/roll + 27 body joints, at knots k = 0..N
            tau_k joint torques;  f_ck floor force at each sole point (4 corners and the ball, per foot)
            lam_ik push of each cradle wall on the shot (palm, thumb, 3 fingers)
            dt of the three segments: turn (to keyframe 2), strike (to release), follow-through

minimize    -(distance past the rim) + w * |x - keyframes|^2 (shrinking) + small torque terms

subject to  M(q)a + c(q,v) - passive + J_s^T F_hand - sum J_c^T f_c = [0; tau]   (MuJoCo mj_inverse)
            m_shot (p_shot'' - g) = F_hand = sum lam_i n_i,  lam >= 0, fingers <= their 1 N m strength
            each sole corner: height >= 0, force pushes, inside friction, force only when touching,
                              no sliding while loaded  (the solver picks flat, toe, pivot or lifted)
            |tau| <= 70-85% of each motor's limit (the rest is headroom for feedback in the simulator),
            URDF joint speeds, joint ranges, self-collision
            the floor carries 0.8-1.3 x the weight at every knot (no hops, no launches)
            put from the shoulder (shot not dropped below the neck, never behind the shoulders),
            feet inside the circle, landing inside the sector, a balanced stance to start and to end in
```

The hand's cradle is measured, not assumed: the pilot keyframe is held under physics, and each
hand part the settled shot touches becomes a wall. A finger can push only as hard as its 1 N m
motor resists. The three keyframes start the solve and pull on it; the pull shrinks round by
round, so the physics decides in the end.

```bash
python -m src.traj_opt --starts 3 --workers 3               # solve; docs/runs/traj_opt/
python -m src.traj_opt --play docs/runs/traj_opt/start_00   # MuJoCo physics, pictures
mjpython -m src.traj_opt --view docs/runs/traj_opt/start_00 # watch it
python -m src.traj_opt --list docs/throw_optimization       # a plan's knots: feet, loads
python -m src.traj_opt --export docs/throw_optimization --knot 10 --out configs/experiments/MY_POSE.json
```

Every setting of the solve (knots, bounds, margins, weights, rounds, IPOPT options, the keyframe
files) is in [configs/throw/optimization.yaml](configs/throw/optimization.yaml), and every setting
of the physics playback (timing, gains, tracker, what counts as landed or fallen) in
[configs/throw/playback.yaml](configs/throw/playback.yaml). A variant file starts with
`extends: optimization.yaml` and states only what differs; pass it with `--config FILE`
(`--playback-config FILE` for `--play`/`--view`). Each start of a run saves the config it used as
`config.yaml`, so `--config RUN_DIR/start_00/config.yaml` repeats it. `--export` writes one
knot of a plan as a pose file (feet where the plan has them, balance solve on), e.g. to start the
next solve from where the optimizer put the feet.

`--play` runs the plan in the full contact simulation with the planned torques plus joint
feedback; nothing holds or launches the shot. It writes `metrics.json` (release, landing,
tracking), `filmstrip.png`, `plan_filmstrip.png` and `throw.gif`. IPOPT needs `cyipopt`
(conda-forge, in `environment.yml`); set `OPENBLAS_NUM_THREADS=1` for speed.

**First physically simulated put** ([docs/throw_optimization](docs/throw_optimization), replay with
`--play docs/throw_optimization`): the shot leaves the hand at the commanded release and MuJoCo's
own flight lands it **3.29 m past the rim, inside the sector** (−15.1°); the robot stays up through
the landing.

| | plan | MuJoCo physics |
| --- | ---: | ---: |
| release time | 1.073 s | 1.095 s |
| release speed / angle | 4.99 m/s / 5.4° | 4.31 m/s / 16.7° |
| release height | 1.73 m | 1.84 m |
| distance past the rim | 3.60 m | **3.29 m** |

The solver chose a standing-put footwork by itself: the throw turns on the right foot's toes and
ball, the left foot lands heel first and flattens into the block, and the right foot leaves the
floor at release. Without the tracking-friendly limits (motor headroom, no load swings) the same
optimizer plans up to 5.2–5.3 m, but those plans could not yet be followed in physics.

<img src="./docs/throw_optimization/filmstrip.png" width="100%"/>

Open: after release the robot topples forward (the planned final stance leans too far for soft
feet), and a foot reaches 2.5 mm past the circle edge, so this put would still be a foul.





## We gots to fix the stuff below onwards
<!-- ### What was wrong -->
### The mechanism that was wrong earlier on

The old shot was welded to the wrist. Its collision mask excluded robot geometry,
so even the hand's existing collision meshes could not push it back. The starting
shot intersected several hand parts; the standing-technique starting pose also
placed it inside the torso. A weld can preserve an impossible relative pose and
cannot model a physical grasp. Historical plots and distance fixtures from that
model are not evidence of contact-valid throws.


### Current behavior

- `assets/h1_2_shotput_scene.xml` defines mass, radius, inertia, collision masks,
  friction and solver settings. Every visual robot mesh has a corresponding shot
  collision surface, including the wrist shells and logo. MuJoCo uses convex
  mesh collision hulls, which conservatively fill concavities. No invisible
  enlarged hand or artificial shot attachment is added.
- `src/shot.py` fits the initial sphere near `right_hand_site`, checking
  all robot surfaces and the floor. It rejects poses with no feasible placement
  within 60 mm. Reset is the only code path that assigns the shot pose.
- The default wrist roll/yaw now turns the palm upward. The standing-technique's
  first shoulder-roll target changes from -0.158 to -0.65 rad to clear the torso;
  other authored waypoints retain their targets. Arbitrary edited poses can
  still be infeasible and will report an error.
- Subsequent motion is driven by joint torques, gravity and MuJoCo contacts.
  Hardware force limits remain unchanged. An unsupported ball is allowed to
  slip or fall, including in `--hold` and with `run.release_shot: false`.
- The scheduled release commands 80 ms of smooth finger opening. No shot
  position, velocity, applied force or collision mask changes at release.
  Actual separation is recorded when the shot is more than 1 mm from all
  right-hand collision surfaces. Separation before opening is `grip_loss`.
- The optional `pelvis_supported` fixture still exists, addressed by name.
  It supports the pelvis, not the shot.


### Numerical tolerance and failure handling

MuJoCo uses compliant contact, not exact mathematical nonpenetration. The model
uses a 0.5 ms nominal timestep, an elliptic friction cone, Newton solving,
`solref="0.001 1"`, `solimp="0.99 0.9999 0.001 0.5 2"` and a 0.5 mm contact
margin. The initial placement respects that margin to avoid an artificial
repulsive impulse from spawning inside the contact layer. Friction coefficients
are modeling assumptions, not experimentally calibrated hand/shot material data.

Every accepted integration substep checks actual shot contact distances. The
maximum permitted penetration is **1 mm**, including floor impacts. Motion
speed sets an initial subdivision count (at most 2 mm estimated relative travel
per collision query). Difficult steps retry at smaller timesteps, up to 64
substeps. These retries integrate the same forces from the saved starting state;
they never project the ball out of an overlap or synthesize momentum. Nonfinite
states, MuJoCo warnings or unresolved contact violations reject the entire step.

An interactive run then pauses on its last accepted state with an error. A
headless run saves `contact_valid: false` and the reason, and exits unsuccessfully.
The optimizer gives invalid contact, missing landings, early drops and robot
recontact after separation the incomplete-result score. These evaluations still
count toward the search budget. `no verified throw` means exactly that, even if
a numerical best parameter set was saved. A contact-valid run is not necessarily
a legal or successful athletic throw.

See [MuJoCo contact modeling](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters)
and [collision detection](https://mujoco.readthedocs.io/en/stable/computation/index.html#collision-detection).
The checks apply to the supplied runner/controller, including GUI, snapshots,
hold, waypoints, comparisons and optimization. Loading the XML in a separate
program retains collisions but does not run the Python placement/validity checks.
Finite timesteps, convex collision approximations and uncalibrated materials do
not establish perfect real-world contact fidelity for arbitrary motions.

### Inspect and reproduce

```bash
# A contact-supported palm-up hold; inspect hand forces and separation status.
python run_shotput.py --headless --mode balance --duration 1 \
  --render --snapshot-times 0 0.5 1 --output-dir /tmp/shot-contact-hold

# Interactive inspection on macOS; P to run, N for one nominal physics step.
mjpython run_shotput.py --mode balance --paused
```

`metrics.json` reports the shot dimensions, maximum total/robot penetration,
validity/error, maximum substeps, opening-command time, actual separation time,
release reason and subsequent robot contact. `telemetry.npz` adds per-step
penetration maxima, hand contact counts and normal forces. Snapshots and viewer
overlays report measured contact status. Old throw trajectories may lose the
shot during their push and need subsequent motion/grasp tuning; the physics
must expose that failure rather than keeping the ball attached artificially.


<!-- we now have finished talking about the shot/hand contact model and everything related to it 
that was earlier present in the shot_contact.md file -->

## The Source Code

### shot.py
i see that we have the ballistics in shot.py. what is it good for? absolutely nothing.

it will help compute the distance travelled, the horizontal distance and everything... 
easy peasy... 9th grade physics. nothing fancy. let's move on.

### kinematics.py

here we talk about the kinematics that include jacobians, forward kinematics, joint indexing, CoM, and inverse kinematics (solve_planar_leg_ik).

### dynamics.py

here is the dynamics part: generalized mass matrix M(q), Coriolis/centrifugal/gravity bias forces C(q, qdot), joint gravity compensation, and contact forces/GRF/CoP.


### controller.py

this one stiches together all the pieces we have talked about yet. 
it makes use of the shot.py file we just talked about.


| File / function | Read it to understand | Edit it when you want to… |
| --- | --- | --- |
| [run_shotput.py](run_shotput.py), `main()` | CLI, model loading, run selection, outputs, saved diagnostics | Add experiment options, comparisons, measurements or plots |
| [configs/README.md](configs/README.md), experiment JSON | Angle, timing, starting-position, named-pose knobs | Change experiment values without editing Python |
| [configuration.py](src/configuration.py) | Inheritance, validation, resolved snapshots | Extend the configuration format |
| [controller.py](src/controller.py), `ThrowTrajectoryParams` | Plain access to the loaded values | Extend parameter handling |
| `reset()` | Initial pose, floor alignment, collision-free ball placement, optional pelvis support | Change initial stance or eventually rear-facing base orientation |
| `build_keyframe_postures()` | Initial, weight-shift, extended joint targets | Add asymmetric power stance or more posture references |
| `step()` | Phases, interpolation, PD/bias/balance torques, release, `mj_step` | Add foot paths, state transitions, separate joint-group timing |
| `run_rollout()` | Logging and approximate success checks | Add contact events, sole clearance, slip, tracking error, legality |
| [kinematics.py](src/kinematics.py) | Joint addresses, Jacobians, CoM, velocity contributions, leg IK | Implement IK or inspect hand/shot velocity |
| [dynamics.py](src/dynamics.py) | Mass matrix M(q), bias forces C(q, qdot), gravity torques, contacts/GRF/CoP | Inspect ground reaction forces or full equations of motion |
| [shot.py](src/shot.py) | Free-flight equations, landing/angle prediction | Compare releases or improve impact measurement |
| [visualization.py](src/visualization.py) | Playback, body/hand snapshots, inspection times | Add cameras, overlays, checkpoints |
| [trajectory_optimizer.py](src/trajectory_optimizer.py) | Parameter mapping, reward, candidate/coordinate search | Tune an already-working motion |


The loop is: **choose target → compute torques → clip to limits → advance MuJoCo → record the actual result**. A target angle is not guaranteed to be reached, especially during fast motion or saturation.

The controller uses `tau = kp * angle_error + kd * speed_error + feedforward`, followed by a CoM-based ankle/hip correction. It does not solve a constrained whole-body inverse-dynamics/contact-force optimization. The `solve_planar_leg_ik()` helper exists but is **not called** by the current controller. It models a simplified two-link leg, clips unreachable targets, and does not solve lateral motion, foot yaw, or whole-body balance.



## Config files and your own pose experiments

Experiment presets now live in [configs/](configs/README.md). Start with the
[editable pose example](configs/experiments/pose_lab.json). The
[config guide](configs/README.md) covers inheritance, tuning, saved runs, and
moving through several poses with the shot still attached.

```bash
# From 580/shotputter: copy, edit, and preview your own initial pose.
cp -n configs/experiments/pose_lab.json configs/experiments/my_pose.json
mjpython run_shotput.py --config configs/experiments/my_pose.json --preview

# Save t=0 body and hand pictures.
python run_shotput.py --config configs/experiments/my_pose.json \
  --preview --headless --output-dir docs/runs/my_pose_picture_001

# Watch a slow four-pose motion while the shot stays attached.
mjpython run_shotput.py --config configs/experiments/slow_transition.json
```

`--preview` opens at t=0; P then runs a physical hold. Use
`--hold --headless --duration 5` to test the pose under physics.
The six original presets and their numerical results have been preserved.

## 1. Open the simulator and inspect the initial hold

```bash
mjpython run_shotput.py --mode balance --paused
```

On macOS use **`mjpython` for the interactive viewer**, and ordinary **`python` for headless physics, plots, and offscreen images**. See [MuJoCo's viewer documentation](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer).

The viewer opens frozen at **t = 0**, with the ball held. Pausing freezes time; it does not test whether the pose balances. Press **P** to let gravity and the controller act.

| Key | Action |
| --- | --- |
| **P** | Play / pause physics |
| **N** | Pause and advance one physics timestep: currently 0.0005 s |
| **F** | Pause and advance approximately 0.05 s |
| **G** | Pause and advance to the next inspection checkpoint; after the last, advance 0.25 s |
| **R** | Reset to the initial hold and pause |
| **Esc** / close window | Exit |

Use the mouse to orbit, pan, and zoom. The overlay shows time, controller interval, and measured shot/contact status. Use **P** for our playback control. The viewer displays a copy of the simulation state; mouse perturbations and state sliders on that copy do not drive the controller's physics state.

Then inspect the current glide baseline:

```bash
mjpython run_shotput.py --mode glide --paused --speed 0.25
```

Press **G** repeatedly. Default checkpoints are 0.000, 0.350, 0.490, 0.630, 0.774, 0.920, and 1.340 seconds. These are clock-based inspection points, not detected foot contacts. The opening command is scheduled near 0.918 s; actual separation is determined by contact and may occur earlier as grip loss. Slow motion changes playback pacing, **not** the physics timestep. Rendering performance can make playback slower than requested.

To begin at push start, after actually simulating the preceding motion:

```bash
mjpython run_shotput.py --mode glide --start-time 0.63 --paused
```

## 2. Save pictures and measurements before changing anything

A verified example is already in [docs/glide_walkthrough](docs/glide_walkthrough). Start with the [initial-hold image](docs/glide_walkthrough/phases/frame_00_body.png) and [hand close-up](docs/glide_walkthrough/phases/frame_00_hand.png).

![Actual baseline states, with right-hand close-ups below](docs/glide_walkthrough/phases/phase_sequence.png)

![Joint motion, foot forces, forward travel, and ball speed](docs/glide_walkthrough/motion_diagnostics.png)

Generate your own experiment:

```bash
python run_shotput.py --headless --mode glide --render \
  --output-dir docs/runs/glide_001
```

Or choose inspection times, including the initial hold:

```bash
python run_shotput.py --headless --mode glide \
  --snapshot-times 0 0.35 0.49 0.63 0.90 0.92 1.34 \
  --output-dir docs/runs/glide_custom
```

Snapshots show **states reached by physics**, not joints teleported into target poses. Times round up to a physics timestep. Snapshot times may extend beyond `--duration`; rendering runs a separate forward simulation.

| Output | What it tells you |
| --- | --- |
| `metrics.json` | Exact parameters, actuator names, release/landing measurements, rough standing/foul checks |
| `resolved_config.json` | Complete inherited settings and CLI overrides; reload with `--config` |
| `pose_targets.json` | Generated initial/power/release/recovery targets by joint name |
| `telemetry.npz` | Arrays at every physics step: joint angles/speeds, torques, pelvis/CoM, shot position/velocity, foot forces |
| `motion_diagnostics.png` | Whether legs move, when each foot is loaded, pelvis travel, and shot speed |
| `phases/phase_sequence.png` | Body and hand views at each checkpoint |
| `phases/frame_00_body.png`, `frame_00_hand.png`, etc. | Individual images for full-size inspection |
| `phases/snapshots.json` | Time, phase, foot-body positions, forces, CoM, ball state, and measured shot/contact status for each image |

Foot positions in JSON are **ankle-body origins**, not sole clearance; their z coordinate is positive even with soles on the floor. At t=0 a foot may just touch the floor while its contact force is zero. Examine the settled state before judging support. The CoM trace includes the shot before release and excludes it afterward: its jump at release reflects a change in the mass being measured.

Ball speed after release includes gravitational acceleration and impact. The maximum of the entire trace is **not** release speed. Use `release_speed_m_s` in the saved metrics.
We can inspect arrays ourselves as follows.
```bash
python - <<'PY'
import numpy as np
data = np.load('docs/runs/glide_001/telemetry.npz')
print(data.files)
print('Joint-array shape:', data['joint_pos_rad'].shape)
print('Left/right knee angles:', data['joint_pos_rad'][:, [3, 9]])
PY
```

Headless physics and plots need no viewer. Offscreen 3D rendering still needs graphics access. On macOS, a `CoreGraphics connection` error means the process cannot reach the graphics session; run the render command from a normal logged-in desktop terminal. Omit `--render` to get measurements and diagnostic plots without 3D rendering.

## 3. Run one experiment at a time

`--headless --mode balance` now runs **only balance**, without silently running all six modes and an optimizer.

```bash
# Hold the shot under physics, without releasing it.
python run_shotput.py --headless --mode balance --duration 5 \
  --output-dir docs/runs/hold_001

# Establish the stationary arm baseline, then add leg and torso motion.
python run_shotput.py --headless --mode arm_only \
  --output-dir docs/runs/arm_001
python run_shotput.py --headless --mode full_body \
  --output-dir docs/runs/standing_001

# Watch the saved optimized preset; this does not run a new search.
mjpython run_shotput.py --mode optimized_glide --paused

# Explicitly run a fresh parameter search, then measure its result.
python run_shotput.py --headless --mode glide --optimize \
  --max-evals 35 --output-dir docs/runs/search_001

# Full six-mode comparison, search, diagnostic figures, and phase images.
python run_shotput.py --headless --mode compare \
  --max-evals 35 --render --output-dir docs/runs/comparison_001
```

`compare` always runs the suite and a fresh search. Each preset’s `run.comparison_duration_s` retains its original 2.0/2.6 s duration; `--duration` controls individual experiments and the viewer loop. `--render` adds phase images. Single runs default to the configured 3 s, long enough for current throws to land; extend this for longer throws. A null landing can mean the experiment ended before impact.

Change a numeric parameter without editing code:

```bash
mjpython run_shotput.py --mode glide --paused --speed 0.25 \
  --set glide_stagger_rad=0.10

python run_shotput.py --headless --mode full_body \
  --set push_duration_s=0.40 --set release_fraction=0.75 \
  --output-dir docs/runs/standing_timing_001
```

These are experiments, not recommended winning values. `glide_stagger_rad` offsets leg angles; it does not create a step. For persistent changes, create a child config as described in [configs/README.md](configs/README.md). Default output folders are timestamped under `docs/runs/`. Explicit folders containing results require a new name or `--overwrite`. `docs/runs/` is ignored by Git; move selected final results somewhere tracked to preserve them.

## 6. What the measurements establish

Reproduced on October 31, 2026, using the default presets and 2.6 s rollouts:

| Mode | Release speed (m/s) | Flight distance from release (m) | Distance from circle center (m) |
| --- | ---: | ---: | ---: |
| `balance` | No release | — | — |
| `pelvis_supported` | 2.457 | 1.389 | 1.763 |
| `arm_only` | 2.042 | 1.115 | 1.452 |
| `full_body` | 2.529 | 1.520 | 1.900 |
| `glide` | 2.770 | 1.752 | 2.953 |
| `optimized_glide` saved preset | 3.013 | 1.887 | 3.354 |

All pass the current pelvis-height and approximate front-foot checks. That does **not** certify a legal throw. `pelvis_supported` also has artificial external support.

During `glide`'s nominal shift interval, **0.35–0.63 s**, both feet remain loaded above 300 N. Left/right knee-angle excursions are only about **0.034 rad (1.9°)**. The pelvis starts near x=0.720 m and reaches only x=0.726 m at push start. Its forward velocity contribution to the hand at release is approximately **−0.20 m/s**. The legs extend later, during the push; the approach is not a traveling glide. The optimized preset also retains two-foot support through its shift interval.

The baseline starts at x=+0.72 m and optimized preset at +0.84 m, already in the **front** half of the circle. `reset()` leaves the robot facing generally toward +x. There is no rear-facing start at the back. Improved center distance partly reflects initial placement and release reach, as well as speed. Use matched initial positions to isolate technique.

Distance definitions:

- `simulated_flight_distance_m`: horizontal displacement from release to first detected impact.
- `simulated_origin_distance_m`: radial distance of impact from circle center.
- `approx_circle_edge_distance_m`: center distance minus radius, 1.0675 m. Thus 3.354 m from center is about **2.287 m from the rim** in this approximation.

Competition measurement runs from the nearest first-impact mark to the inner circle edge, along a line through the center. Our simulation uses a height-threshold impact sample and does not model an indentation. Treat rim distance as approximate. See [World Athletics Technical Rules, TR32.20](https://worldathletics.org/download/download?filename=0ed43077-8e08-492b-a4b3-267f27c18d0b.pdf&urlslug=C1.1+%26+C2.1+-+Competition+Rules+%26+Technical+Rules).

The checks only require pelvis height >0.72 m and estimate foremost foot as ankle-x +0.174 m. They ignore foot rotation, the rest of the circular rim, body contacts, exit timing, and the shot's neck/shoulder path. The sector contributes a soft optimizer penalty; there is no comprehensive legality validator.

## 7. Turn the corrected glide transcript into a controller

Your transcript's central instruction is to **arrive in a good standing power position with momentum**, then finish. My recommendation is to build the standing delivery first and add the approach afterward.

The phase interpretation below comes from that transcript. Robot targets and transition tests are proposed engineering choices. World Athletics' [2017 shot-put biomechanics report](https://worldathletics.org/download/download?filename=7faf6abe-888c-4296-ad4e-4243435d27b4.pdf&urlslug=Women%27s+shot+put+-+2017+IAAF+World+Championships+Biomechanical+report) also distinguishes right-foot push-off, right-foot touchdown, brace-leg touchdown, and release. It supports measuring these separately; its human athlete values are not robot targets.

| Transcript phase | What to build / observe | Current implementation |
| --- | --- | --- |
| Hold below right ear | Reachable neck-side shot pose, balance, tolerable arm loading | Palm-up contact hold; inspect placement and load |
| Establish standing power position | Left foot inside front board, right near middle; asymmetric stance | Generic squat, no explicit foot placements |
| Load / unseat from rear | Rear-facing setup, right support, controlled pelvis shift, optional drop | Forward-facing two-foot crouch near front |
| Drive | Right knee extends; left leg travels low and linearly; planned ankle orientation | Small symmetric reference shift |
| Right-foot re-ground | Right lands near middle with controlled forefoot-oriented contact | No right-foot landing event or target |
| Left-foot plant | Left lands shortly after right, preserving useful momentum | No swing-foot path or ordered plant detection |
| Turn and put | Left-arm opening, right knee/hip/shoulder rotation, then arm extension | One shared interpolation clock |
| Release and recover | Detach without velocity kick; remain within bounds afterward | Timed finger opening, measured separation, recovery posture; rough checks |

### Phase A — Understand and improve the standing delivery

Read `reset()`, `build_keyframe_postures()`, and the `full_body` branch of `step()`. Run paused `balance` and `full_body` viewers. Confirm shot placement, shoulder/elbow configuration, and joint signs with small changes before explosive motion.

Build a **separate asymmetric power stance**, left foot forward and right behind, rather than hoping a pitch offset creates it. Start at modest speed. Seek a repeatable standing put within the circle. Record actual and commanded motion when adding new targets.

**Proceed when:** you can hold the stance under physics, put from it, and explain release position/velocity, limiting torques, and recovery. Keep original modes as comparisons.

### Phase B — Build foot placement and support control without releasing

Use foot sites and Jacobians from `kinematics.py`. Add target foot position **and orientation** trajectories; use IK to obtain joint references. The existing planar IK helps intuition, but the glide needs lateral balance, yaw, and stance-foot constraints. Reject unreachable targets instead of silently clipping IK.

Practice right-support balance, then a slow left-leg reach and plant, shot supported by contact. Move the CoM toward the support foot before unloading the other leg. The current lateral regulator targets the foot midpoint and needs phase-specific support targets. Preserve the planted foot's pose rather than commanding both legs independently against the floor.

**Proceed when:** the intended support foot carries the load, the other visibly clears the floor, touchdown matches its target, and stance-foot slip stays small. A proposed contact detector is vertical foot force >20 N sustained for several steps, with a separate unload threshold to avoid chatter. Tune thresholds from data; they are not current defaults.

### Phase C — Add a static rear start and glide into the power position

Your transcript permits a static start. Use it first. Begin at the rear facing away from the sector, holding the shot, then plan low travel toward world +x: backward relative to the initial body orientation. Check full foot outlines against the circle before choosing a pelvis position.

Add explicit states, for example:

```text
HOLD → LOAD_RIGHT → DRIVE_AND_REACH → RIGHT_TOUCHDOWN
     → LEFT_PLANT → DELIVERY → RELEASE → RECOVERY
```

Each state needs support contacts, pelvis/CoM targets, swing-foot targets, arm targets, minimum duration, observed transition conditions, and a timeout that ends an unsuccessful trial. Require right touchdown before left plant; a clock alone cannot confirm landing.

Retain the transcript's **right ankle dorsiflexion/toe-up during drive and plantar-flexed/forefoot-oriented right re-grounding** as foot-orientation targets to investigate. Check joint-axis signs visually instead of assuming a positive angle means toes up. H1-2 has a rigid foot and ankle joints, not independent human toes. Achieve the required whole-foot orientation and contact behavior within those limits.

Begin slowly, with the shot attached through approach. Arrive in the **verified Phase A power stance** with controlled forward momentum. Log foot x/y/z/yaw, contact events, stance-foot slip, pelvis velocity, and shoulder-vs-pelvis yaw.

**Proceed when:** the right lands near the middle, the left plants forward shortly afterward, and useful forward momentum survives. Torso movement or a plausible animation alone is insufficient.

### Phase D — Sequence the delivery and add release

Give leg drive, pelvis/torso turn, left arm, throwing shoulder, elbow, and wrist their own progress variables. Coordinate from measured left-foot plant, allowing overlap, instead of sharing one `poly`. Preserve the power-position relationship while accelerating the shot; do not impose a long stop between approach and put.

Use `decompose_right_hand_velocity()` to see whether base, torso, and arm contributions help the intended direction. Compare vectors or projections; summing their **magnitudes** does not reconstruct hand speed. The torso joint only yaws; human trunk bending must be represented through feasible hip/base motion.

Start with a bounded release-time sweep. Measure speed, elevation, azimuth, height, and landing together. Keep the no-velocity-assignment release behavior. Finger opening begins at the scheduled command; compare that time with measured separation and reject early grip loss. Contact forces, not finger animation or an attachment, accelerate the ball.

**Proceed when:** approach improves release performance over a same-start standing baseline without relying on a different initial location or failed recovery.

### Phase E — Optimize, validate, then consider a dynamic start

Extend the optimizer only after the motion works. Tune a few variables at a time: stride, glide duration, touchdown gap, hip/shoulder timing, push duration, release time. The default search changes 12 named parameters from `configs/optimizer/glide_search.json`; it cannot discover unrepresented phases or foot paths. Despite older descriptions, it uses candidates and coordinate perturbations, not Powell refinement or direct collocation.

Upgrade evaluation to detect first shot-floor contact, in-sector landing, transformed foot outlines within the circle, non-foot ground contact, and recovery. Make invalid trials fail feasibility checks: soft penalties do not guarantee legality. Check saturation duration per joint, not only the maximum clipped ratio. Add URDF velocity limits as feasibility diagnostics.

Vary friction, initial posture, shot mass, and timing errors to measure robustness. Compare at least **standing vs. full glide** and **shared vs. sequenced delivery timing**, using matched conditions and a defined score. Record success rate alongside distance; repeating identical deterministic trials does not establish robustness.

Finally consider the transcript's dynamic drop. Motors and rigid-body joints do not automatically reproduce a human muscle stretch reflex. Treat the drop as controlled loading and measure whether its resulting motion improves the put. Add compliance or actuator dynamics if those effects become part of the question.

For intuition, shot velocity depends on **net impulse accumulated over time**, and net work changes kinetic energy. A high force spike alone is not the objective. A 45° launch is not universal either: height and achievable speed change with posture. `BallisticPlanner` in `shot.py` gives a fixed-speed, fixed-height ideal-flight angle; the robot must choose a jointly feasible release state.

## 8. Verification and your first session

<!-- The cleanup removed postponed-annotation imports, `typing` imports, and function/variable/class-field annotations throughout the Python source. Records have ordinary constructors with the same fields/defaults; optimizer JSON uses plain attributes. Control equations and presets were preserved.

Verification performed:

- Every logged numeric array in all six original 2.6 s modes matched its pre-cleanup counterpart **exactly**.
- An eight-evaluation optimizer run reproduced parameters, history, and measurements, excluding runtime.
- The full 35-budget comparison completed and generated figures and JSON.
- Seven physics checkpoints rendered, including t=0 and hand close-ups.
- The macOS viewer opened and exercised step, phase advance, reset, resume, and close.
- The configuration migration adds preserved JSON presets, named poses, controller/search profiles, and self-contained run snapshots. All six numerical rollout arrays and the eight-evaluation search history match their pre-migration versions exactly.
- Eighteen automated checks cover configuration loading/replay/validation, original measurements, custom poses and held-ball transitions, CLI output protection, playback, annotation removal, and scene auditing.

Run the checks:

```bash
python -m unittest discover -s tests -v
``` -->

For your first session: open the initial hold, watch the baseline at quarter speed, inspect joint/foot-force plots, and read `build_keyframe_postures()` beside the corrected transcript. Your first substantial controller change should be a **verified asymmetric power stance and its standing put**. That gives the future glide a concrete destination.
