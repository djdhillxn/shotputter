# Shot-Putting Humanoid 
<!-- Algirht....so what do we got here... -->
<!-- understand the baseline, then build a glide -->
We simulate a Unitree H1-2 humanoid robot to put a 7.26 kg shot in MuJoCo. 

The robot plans the whole throw by trajectory optimization, starting from four keyframe poses we
give it as human priors, and MuJoCo's physics then plays the plan back with nothing holding or
launching the shot. Our best put so far lands 3.93 m past the rim in physics, with the robot
standing at the end and both feet inside the circle. The method and the results are written up in
[our final paper](final_paper/cs580_robotics_the_final_one.pdf) and summed up in
[the lightning talk's slides](final_paper/lightning_presentation.pdf).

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

With the environment active, a throw from start to finish is three commands, explained in
[the trajectory optimization section](#maximizing-our-throw-distance-using-trajectory-optimization):

```bash
python -m src.traj_opt --out docs/runs/my_run               # plan the throw: 3 starts, about 12 minutes
python -m src.traj_opt --play docs/runs/my_run/start_00     # run start 00's plan in MuJoCo physics
mjpython -m src.traj_opt --view docs/runs/my_run/start_00   # and watch it
```

`docs/runs/my_run/best.json` says which start did best (`best_start`); put its number in place of
`00`. On macOS the MuJoCo viewer needs `mjpython` (it comes with MuJoCo, in the environment);
everything else runs with plain `python`.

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
| `the_pilot.json` | the balanced start, both feet where they stay through the throw (no step), after its own balance solve |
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
mjpython run_shotput.py --config configs/experiments/the_pilot.json --preview
```
<!-- or use --paused as the parameter instead of preview to start the robot demonstration at your own pace -->

It opens paused for inspection and tweaking. Edit the first waypoint's `posture` for the
joint angles and `start_pose.planted_foot_heading_deg` for body heading. The initial
view shows the face turned toward the right; `run.camera_azimuth_deg` adjusts
the view independently of the pose. This config holds the shot and has no
throwing sequence. [See the saved body/hand preview](docs/standing_sideways_preview/phases/phase_sequence.png).

The trajectory optimization below takes these four files from the `keyframes:` list of
[configs/throw/optimization.yaml](configs/throw/optimization.yaml), one at each phase boundary of
the throw: `the_pilot` at the start, `the_one_after_the_initial_stance` at the end of the turn,
`the_release_position` at the release, and `the_final_resting_one` at the end, once the robot has
come to rest. A file with `balance_solve` on (the pilot and the finish) is first settled into the
nearest pose that stands. `python -m src.stance configs/experiments/the_pilot.json` reports what
that solve changes, joint by joint, and with `--write-solved` it also stores the result in the
file's read-only `solved` records, which the Waypoint Explorer shows.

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

We can change starting position, joint targets, the balance solve, control gains,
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
python -m src.inspect_h1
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

We draw this figure with `python docs/draw_shotput_arena_layout.py`, which writes
`docs/shotput_arena_layout.svg` and `.png`. The scene draws the same markings in MuJoCo: the stop
board, the two sector lines, and an arc every metre past the rim (the even metres in colour).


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
of the physics playback (timing, gains, tracker, what counts as landed or fallen) in its
`playback:` section. A variant file starts with
`extends: optimization.yaml` and states only what differs; pass it with `--config FILE`
(also for `--play`/`--view`, which otherwise use the run's own `config.yaml`). Each start of a run saves the config it used as
`config.yaml`, so `--config RUN_DIR/start_00/config.yaml` repeats it. `--export` writes one
knot of a plan as a pose file (feet where the plan has them, balance solve on), e.g. to start the
next solve from where the optimizer put the feet.

`--play` runs the plan in the full contact simulation with the planned torques plus joint
feedback; nothing holds or launches the shot. It writes `metrics.json` (release, landing,
tracking), `filmstrip.png`, `plan_filmstrip.png` and `throw.gif`. IPOPT needs `cyipopt`
(conda-forge, in `environment.yml`); set `OPENBLAS_NUM_THREADS=1` for speed.

**A run, start to finish.** We give each run its own folder with `--out` (`traj_opt` reuses a
folder without asking, so a new name for each experiment), then play and watch its best start:

```bash
python -m src.traj_opt --out docs/runs/my_run                       # solve the starts of optimization.yaml
cat docs/runs/my_run/best.json                                      # "best_start": the start to look at
python -m src.traj_opt --play docs/runs/my_run/start_02             # that start in MuJoCo physics: metrics, pictures
mjpython -m src.traj_opt --view docs/runs/my_run/start_02           # watch it at quarter speed, looping
mjpython -m src.traj_opt --view docs/runs/my_run/start_02 --bucky   # the same, with the Bucky Badger logo on the chest
```

The three starts of `optimization.yaml` (three guesses at how long each phase lasts; the solver
then chooses the durations) solve in parallel, one process and one progress bar each: about 12
minutes and 3.3 GB of memory together on our 8 GB M1 MacBook Pro, so we run one solve at a time.
IPOPT's log of each round grows as it goes (`tail -f docs/runs/my_run/start_00/ipopt.round1.txt`).
`best.json` picks, among the starts that meet every constraint and are trusted between knots, the
one with the lowest objective. A run folder holds:

| File | What it holds |
| --- | --- |
| `best.json` | every start's distance, release time, objective and worst constraint violations; the best start |
| `start_XX/plan.npz` | the plan: knot times, poses, velocities, torques, floor and cradle forces, the release knot |
| `start_XX/summary.json` | the plan's release and landing, each phase's duration and saturated motors, keyframe gaps, violations |
| `start_XX/config.yaml` | the whole config it was solved with (`--config` it to solve the same again) |
| `start_XX/cradle.json` | the hand's cradle, measured from the pilot's physical hold |
| `start_XX/ipopt.roundN.txt` | IPOPT's log of round N |
| `start_XX/metrics.json`, `rollout.npz` | after `--play`: what the physics did (release, landing, tracking, fell or not, feet in the circle) and its frames |
| `start_XX/filmstrip.png`, `plan_filmstrip.png`, `throw.gif` | after `--play`: stills of the physics rollout, stills of the plan itself, the whole rollout |

`--view` replays `rollout.npz` (if `--play` has not made one, it runs the physics first, without
pictures), so the viewer shows exactly the throw that `metrics.json` measured. The red disk on the
floor marks where the shot first landed, the point the throw is measured from. `--bucky` (with
`--play` or `--view`) draws the Bucky Badger logo on the robot's chest for videos: the pictures and
the viewer use a copy of the scene that wears it ([src/looks.py](src/looks.py)), and the simulation
never sees it. It needs the logo as `assets/bucky.png`, a PNG with a transparent background;
UW–Madison gives the Bucky logo files out on request
([brand.wisc.edu](https://brand.wisc.edu/visual-identity/logos/), Mascot logo).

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

**Latest put** (`docs/runs/rock_solid_finish`, its best start `start_02`, solved on 2026-11-26 with
the default `configs/throw/optimization.yaml` of that day; `docs/runs/` is not in git, so re-solve
with the commands above): MuJoCo's flight lands the shot **3.93 m past the rim**, inside the sector (−12.4°), and
it rolls on 0.54 m. The robot does not fall (its pelvis never drops below 0.75 m): the balance
finish takes over 0.27 s after the release and brings it to rest on both feet, which stay inside
the circle (at most 1.051 m from its centre; the rim is at 1.0675 m).

| | plan | MuJoCo physics |
| --- | ---: | ---: |
| release time | 1.115 s | 1.119 s |
| release speed / angle | 5.07 m/s / 9.5° | 5.12 m/s / 9.9° |
| release height | 1.78 m | 1.80 m |
| distance past the rim | 3.87 m | **3.93 m** |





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
- With `balance_solve.shot_in_palm` the balance solve turns the palm upward so the
  free shot rests in it, clear of the torso. Arbitrary edited poses can still be
  infeasible and will report an error.
- Subsequent motion is driven by joint torques, gravity and MuJoCo contacts.
  Hardware force limits remain unchanged. An unsupported ball is allowed to
  slip or fall, including in a hold.
- At the planned release the physics playback (`--play`) opens the right fingers
  over 80 ms (`release.finger_open_s`). No shot position, velocity, applied force
  or collision mask changes at release. Actual separation is recorded when the
  shot is more than 1 mm from all right-hand collision surfaces. Separation
  before opening is `grip_loss`.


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
A contact-valid run is not necessarily a legal or successful athletic throw.

See [MuJoCo contact modeling](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters)
and [collision detection](https://mujoco.readthedocs.io/en/stable/computation/index.html#collision-detection).
The checks apply to the supplied runner/controller, including the viewer,
snapshots, holds and the physics playback of a planned throw. Loading the XML in a separate
program retains collisions but does not run the Python placement/validity checks.
Finite timesteps, convex collision approximations and uncalibrated materials do
not establish perfect real-world contact fidelity for arbitrary motions.

### Inspect and reproduce

```bash
# A contact-supported palm-up hold; inspect hand forces and separation status.
python run_shotput.py --config configs/experiments/the_pilot.json --headless --duration 1 \
  --render --snapshot-times 0 0.5 1 --output-dir /tmp/shot-contact-hold

# Interactive inspection on macOS; P to run, N for one nominal physics step.
mjpython run_shotput.py --config configs/experiments/the_pilot.json --paused
```

`metrics.json` reports the shot dimensions, maximum total/robot penetration,
validity/error, maximum substeps, the release reason and separation time, the
peak foot force, and the standing and front-foot checks. `telemetry.npz` adds
per-step penetration maxima, hand contact counts and normal forces. Snapshots
and viewer overlays report measured contact status. A pose that loses the shot
shows it: the physics must expose that failure rather than keeping the ball
attached artificially.


<!-- we now have finished talking about the shot/hand contact model and everything related to it 
that was earlier present in the shot_contact.md file -->

## The Source Code

### shot.py
i see that we have the ballistics in shot.py. what is it good for? absolutely nothing.

it will help compute the distance travelled, the horizontal distance and everything... 
easy peasy... 9th grade physics. nothing fancy. let's move on.

### kinematics.py

here we talk about the kinematics that include joint indexing, the shot's position and velocity, CoM, and grounding a pose on its planted foot (with the other foot's toe touch).

### dynamics.py

here is the dynamics part: the feet's contact forces/GRF/CoP, each keyframe file's pose and the URDF joint speed limits for the trajectory optimization, and the path timing (TOPP-RA) through the keyframes.


### controller.py

this one stiches together all the pieces we have talked about yet. 
it makes use of the shot.py file we just talked about.


| File / function | Read it to understand | Edit it when you want to… |
| --- | --- | --- |
| [run_shotput.py](run_shotput.py), `main()` | CLI, model loading, preview or hold of a pose file, outputs, saved diagnostics | Add options, measurements or plots |
| [configs/README.md](configs/README.md), keyframe JSON | Start pose, balance solve, joint-angle knobs | Change a pose without editing Python |
| [configuration.py](src/configuration.py) | Inheritance, validation, resolved snapshots; the YAML configs of the optimization | Extend the configuration format |
| [controller.py](src/controller.py), `ThrowTrajectoryParams` | Plain access to the loaded values | Extend parameter handling |
| `reset()` | Initial pose, floor alignment, balance solve, collision-free ball placement | Change how a pose is put on the floor |
| `step()` | The hold: PD, static torques, CoM balance, `mj_step` | Change the hold controller |
| `run_rollout()` | Logging and approximate success checks | Add contact events, sole clearance, slip, tracking error, legality |
| [stance.py](src/stance.py) | Balance solve of a pose, the shot's cradle, static forces and torques, ankle feedback, the "solved" records | Change how a pose is made to stand |
| [kinematics.py](src/kinematics.py) | Joint addresses, CoM, shot state, grounding on the planted foot | Inspect the shot or the stance foot |
| [dynamics.py](src/dynamics.py) | Contacts/GRF/CoP, keyframe poses, URDF speed limits, path timing (TOPP-RA) | Inspect ground reaction forces or time the keyframe path |
| [shot.py](src/shot.py) | Free-flight equations, landing/angle prediction | Compare releases or improve impact measurement |
| [traj_opt.py](src/traj_opt.py) | The whole-body trajectory optimization and its CLI | Change the optimization problem |
| [playback.py](src/playback.py) | Physics playback of a solved throw, its knots, the pose-file export | Change how a plan is followed in physics |
| [visualization.py](src/visualization.py) | Viewer, body/hand snapshots, inspection times | Add cameras, overlays, checkpoints |
| [inspect_h1.py](src/inspect_h1.py) | Model audit, URDF limits | Investigate limits, masses, axes, indexing |
| [utils.py](src/utils.py) | Rotations and headings, mesh vertices, the min-jerk blend, the camera and offscreen frames | Add a helper more than one file needs |
| [looks.py](src/looks.py) | What the pictures and the viewer draw besides the physics: the Bucky Badger logo (`--bucky`) | Dress the robot for a video without touching the simulation |
| [waypoint_explorer.py](waypoint_explorer.py) | The browser editor of the keyframe pose files | Change a pose's joint angles by eye |


The loop is: **choose target → compute torques → clip to limits → advance MuJoCo → record the actual result**. A target angle is not guaranteed to be reached, especially during fast motion or saturation.

The controller holds a pose with `tau = kp * angle_error + kd * speed_error + feedforward` (the balance solve's static torques), followed by a CoM-based ankle correction. It does not solve a constrained whole-body inverse-dynamics/contact-force optimization; the tsid tracker and the finish of the physics playback do (src/playback.py).

The tests are in `tests/`, one file per part: `python -m unittest discover -s tests` runs all 74
(about 40 s), and while we change one part we run only its file, e.g.
`python -m unittest tests.test_traj_opt`.



## Config files and your own pose experiments

Keyframe pose files live in [configs/experiments/](configs/README.md). Start from one of
them, or make a new one with the Waypoint Explorer's New File button. The
[config guide](configs/README.md) covers the file format, inheritance, the balance solve,
and saved runs.

The Waypoint Explorer is a page in the browser: `python waypoint_explorer.py` serves it at
<http://localhost:8050/waypoint_explorer.html>, and it saves straight into `configs/experiments/`.

```bash
# From 580/shotputter: copy, edit, and preview your own pose.
cp -n configs/experiments/the_pilot.json configs/experiments/my_pose.json
mjpython run_shotput.py --config configs/experiments/my_pose.json --preview

# Save t=0 body and hand pictures.
python run_shotput.py --config configs/experiments/my_pose.json \
  --preview --headless --output-dir docs/runs/my_pose_picture_001
```

`--preview` opens at t=0; P then runs a physical hold (a pose needs the balance solve on to be
held). Use `--headless --duration 5` to test the pose under physics.

## Open the simulator and inspect the initial hold

```bash
mjpython run_shotput.py --config configs/experiments/the_pilot.json --paused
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
