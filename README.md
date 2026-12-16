# Shot-Putting Humanoid 
<!-- Algirht....so what do we got here... -->
<!-- understand the baseline, then build a glide -->
We simulate a Unitree H1-2 humanoid robot to put a 4 kg shot in MuJoCo. 

The robot plans the whole throw by trajectory optimization, starting from four keyframe poses we
give it as human priors, and MuJoCo's physics then plays the plan back with nothing holding or
launching the shot. With every motor at full strength the shot lands 6.39 m past the rim in
physics, but the robot falls after the release; at 80 % strength it lands 5.22 m past the rim,
with the robot standing at the end and both feet inside the circle ([our results](#our-results)).

<!-- the marquee: the video of the E1 100 % throw goes here (final_submitted_results/e1_cap_100). A README on GitHub plays no MP4 from the repository: drag its throw.mp4 into GitHub's editor, which uploads it and writes the link, or show a GIF made from it -->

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
conda create -n shotputter --override-channels -c conda-forge python=3.14.6 cyipopt=1.7.0
conda activate shotputter
pip install -r requirements.txt
```
where `conda create` makes the environment with Python and IPOPT, the solver of our trajectory
optimization (conda-forge's `cyipopt` comes with IPOPT built; from pip it would have to be
compiled), and `pip` installs the pinned packages of `requirements.txt` into it. Every command
below runs from the project root, with the environment active.
<!-- `environment.yml` installs the pinned packages from `requirements.txt`.
All commands below run from this folder with the environment active. -->

## Reproducing the experiments

Our two experiments have one config per setting in
[configs/trajopt/experiments/](configs/trajopt/experiments), each a variant of `optimization.yaml`:

| Experiment | Settings | Config files |
|---|---|---|
| E1, maximum distance vs. torque budget | every motor at 100, 80 and 60 % strength, in the plan and in physics | `e1_cap_100.yaml`, `e1_cap_080.yaml`, `e1_cap_060.yaml` |
| E2, target distance at least effort | land 3.5, 4.5 and 5.5 m past the rim (to within 1 cm in the plan and 20 cm in physics) with the least torque effort, at the nominal caps | `e2_target_3.5m.yaml`, `e2_target_4.5m.yaml`, `e2_target_5.5m.yaml` |

A motor's nominal cap is the share of its own URDF torque limit that `optimization.yaml` lets a plan
use: 85 % for the hips, knees and torso, 80 % for the shoulder pitch and roll, 70 % for the shoulder
yaw, elbow and wrist, and 60 % for the ankles (the rest is headroom for the feedback that tracks the
plan in physics). E1 lowers `robot.motor_strength` for all 27 motors alike: it scales those caps,
and the physics replay holds every motor to that share of its URDF limit.

E1 and E2 use the 4 kg shot. Its diameter is 110 mm, the same as the 7.26 kg baseline.

With the environment active, one command runs all six settings, one after another:

```bash
bash run_experiments.sh
```

For each setting, [run_experiments.sh](run_experiments.sh) solves the optimization from its three
starts, replays every plan each start kept in MuJoCo physics (`--play-candidates`: the solver's own
plan, unless it fails and a backup plan of the same solve passes), and at the end runs
[docs/collect_experiments.py](docs/collect_experiments.py). That script picks one start per setting
(of the starts that the optimizer accepts and that, in physics, release on command within 25 ms of
plan, never touch the shot again, end standing still on their soles alone and stay legal: the
farthest physical throw, or for E2 the least effort among throws within both target tolerances)
and writes the results table (`table.tex`) and its data (`e1.csv`, `e2.csv`) to
`docs/experiments/`. The six settings take hours to solve; their runs go to
`docs/runs/experiments/110mm/`.

```bash
bash run_experiments.sh e1_cap_080 e2_target_4.5m      # only these settings
python docs/collect_experiments.py                    # collect again, without solving anything
```

A setting already solved, or a start already replayed, is skipped when the script runs again, so an
interrupted run can simply be started again. Move `docs/runs/experiments/110mm/<setting>` aside to
start a fresh run of that setting.

### Our results

Our run of `bash run_experiments.sh` on a MacBook is in
[final_submitted_results/](final_submitted_results), apart from the folders the script writes, so a
new run never mixes with it: each setting's three starts (plans, IPOPT logs, physics rollouts and
the video of every replay, backup plans included) and the collected `table.tex`, `e1.csv` and
`e2.csv`. Each setting's reported throw, planned and in MuJoCo physics (E sums each motor's squared
share of its torque limit over the plan):

| Setting | planned (m) | in physics (m) | release speed (m/s) | release angle (°) | release height (m) | effort E (s) | video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E1, motors at 100 % † | 6.76 | 6.39 | 7.00 | 26.3 | 1.85 | 4.63 | [start_00](final_submitted_results/e1_cap_100/start_00/throw.gif) |
| E1, 80 % | 5.15 | 5.22 | 6.23 | 19.4 | 1.88 | 3.32 | [start_01](final_submitted_results/e1_cap_080/start_01/throw.mp4) |
| E1, 60 % ‡ | 4.06 | 4.14 | 5.39 | 11.1 | 1.87 | 2.64 | [start_01](final_submitted_results/e1_cap_060/start_01/throw.mp4) |
| E2, 5.5 m † | – | – | – | – | – | – | [3 attempts](final_submitted_results/e2_target_5.5m) |
| E2, 4.5 m | 4.49 | 4.54 | 5.54 | 19.1 | 1.69 | 0.44 | [start_01](final_submitted_results/e2_target_4.5m/start_01/throw.mp4) |
| E2, 3.5 m | 3.49 | 3.50 | 4.69 | 11.9 | 1.61 | 0.32 | [start_00](final_submitted_results/e2_target_3.5m/start_00/throw.mp4) |

† No start passes every check in physics. For E1 100 % the script reused our solve of 2026-12-07,
from before the latest planner and playback changes (its folder was already there): in its 6.39 m
throw the robot falls after the release and ends outside the circle. At 5.5 m every robot fell,
two after losing the shot early. ‡ A backup plan of the same solve, as the solver's own failed in
physics.

The notebook [shotputter_experiments_final_cs580.ipynb](shotputter_experiments_final_cs580.ipynb)
runs the same 18 solves (six settings, three starts each) in parallel on Google Colab and films
every replay; it shows the numbers of our run there, which are close to these.

## A single throw

With the environment active, a throw from start to finish is three commands, explained in
[the trajectory optimization section](#maximizing-our-throw-distance-using-trajectory-optimization):

```bash
python -m src.traj_opt --out docs/runs/my_run               # plan the throw: 3 starts, 15-30 minutes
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
in the following table.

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
mjpython run_shotput.py --config configs/waypoints/the_pilot.json --preview
```
<!-- or use --paused as the parameter instead of preview to start the robot demonstration at your own pace -->

It opens paused for inspection and tweaking: **P** runs the physics, **R** resets, and saving the
file reloads it ([every key](configs/README.md#the-viewers-keys)). Edit the first waypoint's `posture` for the
joint angles and `start_pose.planted_foot_heading_deg` for body heading. The initial
view shows the face turned toward the right; `run.camera_azimuth_deg` adjusts
the view independently of the pose. This config holds the shot and has no
throwing sequence. [See the saved body/hand preview](docs/standing_sideways_preview/phases/phase_sequence.png).

The trajectory optimization below takes these four files from the `keyframes:` list of
[configs/trajopt/optimization.yaml](configs/trajopt/optimization.yaml), one at each phase boundary of
the throw: `the_pilot` at the start, `the_one_after_the_initial_stance` at the end of the turn,
`the_release_position` at the release, and `the_final_resting_one` at the end, once the robot has
come to rest. A file with `balance_solve` on (the pilot and the finish) is first settled into the
nearest pose that stands ([how](configs/README.md#balance_solve-settle-the-start-pose-so-it-can-stand)).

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
<!-- We describe here the way we write the keyframe configuration that we give 
input as our human prior before we do our trajectory optimization runs. -->
The keyframes or poses that we develop lie in the `configs/waypoints` folder.

<!-- #### Joint arrays and coordinates -->

<!-- For a labeled side-view diagram and a worked example of `solve_planar_leg_ik()`, -->
<!-- see [the planar leg IK explainer](docs/planar_leg_ik.md). -->


The actuator index of each of the 51 joints and the model's coordinates are in
[configs/README.md](configs/README.md#joints-actuators-and-coordinates).



<!-- How to write a keyframe/pose file in `configs/experiments/`.  -->
<!-- Short on purpose; the older `README.md` here is out of date. -->

### The shot

<!-- # Shot/hand contact model -->
We put the women's **4 kg shot with 110 mm diameter** (55 mm radius). World
Athletics TR33.5 permits 4.000 kg shots from **95 to 110 mm** diameter; the larger
regulation diameter is used here. The equivalent uniform-sphere rotational inertia is
`I = 2/5 m r² = 0.00484 kg m²` about each axis. Equivalent bulk density is
approximately 5,740 kg/m³; the gold rendering material is cosmetic, not a claim
that the ball is solid brass. A real layered implement may have different inertia.
The scene file and `optimization.yaml` default to the men's 7.26 kg shot (110 to 130 mm); the
experiment configs set `robot.shot_mass_kg: 4.0`.
Source: [World Athletics technical rules, TR33.4–33.5](https://worldathletics.org/download/download?filename=9bc01db7-f30e-4929-8888-c3db9016f3ed.pdf&urlslug=C1.1+%26+C2.1+-+Competition+Rules+%26+Technical+Rules).


<!-- ## The Humanoid's URDF -->

For programmatically defining the forward kinematics, the shot, 
the shotput arena, and more, we follow MuJoCo's own XML format (MJCF)
by developing the XML file
[assets/h1_2_shotput_scene.xml](assets/h1_2_shotput_scene.xml). Unitree's URDF of the robot,
[assets/h1_2_description/h1_2.urdf](assets/h1_2_description/h1_2.urdf), is the reference for its
joint limits and speeds; it does not run in the simulation.

<!-- After having seen a demonstration of the standing technique, we want to first provide an overview of the humanoid bot that we use, the Unitree H1-2, so as to 
then describe the latter techniques that we have tried that require knowledge of the joints and more of the robot. -->

<!-- ```bash
python -m src.inspect_h1
```
This summary overview markdown file [h1_2_summary.md](docs/h1_2_summary.md) is created using above script having details we obtain from MuJoCo H1-2 model for body mass, inertia, the 51 joints and their corresponding actuator limits, velocity bounds, and some comments.
This script also creates the file [h1_2_model_audit.json](docs/h1_2_model_audit.json) that rigorously details about every aspect of the robot. -->
<!-- (moved 2026-11-27 to configs/README.md, "The model audit") -->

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
variables   x_k    pelvis position and yaw/pitch/roll + 27 body joint angles, at knots k = 0..N
            tau_k  27 joint torques;  f_kc  floor force at each sole point (7 per foot)
            lam_ki push of each cradle wall on the shot (palm, thumb, fingers), until the release
            T_1..3 how long each phase lasts: turn (to keyframe 2), strike (to release) and
                   follow-through (to rest); each phase's knots sit at fixed fractions of it

minimize    -(distance past the rim) + w_kf * |x - keyframes|^2 (shrinking round by round)
            + w_T * (time to release) + w_u * (normalized torque and force rate terms)

subject to  M(q)a + c(q,v) - passive + J_s^T F_hand - sum J_c^T f_c = [0; tau]   (MuJoCo mj_inverse)
            m_shot (p_shot'' - g) = F_hand = sum lam_i n_i,  0 <= lam_i <= a finger's strength
            each sole point: height >= 0, force pushes, inside friction, force only when touching,
                             no sliding while loaded, lifted to move  (flat, toe, pivot or lifted)
            the floor carries 0.8-1.3 x the weight at every knot (no hops, no launches), and each
            loaded foot's centre of pressure stays inside its sole
            |tau| <= 60-85% of each motor's limit (the rest is headroom for feedback in the simulator),
            URDF joint speeds, joint ranges, self-collision
            put from the shoulder (the shot starts at the neck, never drops below it, never goes
            behind the shoulders), feet inside the circle, landing inside the sector
            after the release both feet share load over the recovery window;
            the throw starts (x_0 = x_1) and ends (x_{N-2} = x_{N-1} = x_N) at rest on two flat feet,
            at the end at least 0.27 m apart sideways
```

The hand's cradle is measured, not assumed: the pilot keyframe is held under physics, and each
hand part the settled shot touches becomes a wall. A finger can push only as hard as its 1 N m
motor resists (the plan may use half of that). The four keyframes start the solve and pull on it;
the pull shrinks round by round, so the physics decides in the end. Every setting of the solve and
of the physics playback is in [configs/trajopt/optimization.yaml](configs/trajopt/optimization.yaml);
[configs/README.md](configs/README.md#optimization-and-remaining-constants) explains its variants and
`--config`.

`--play` runs the plan in the full contact simulation with the planned torques plus joint
feedback, each motor held to `robot.motor_strength` of its URDF limit; nothing holds or launches
the shot. It writes `metrics.json` (release, landing, tracking, whether the robot stood and whether
the shot touched it after release), `filmstrip.png`, `plan_filmstrip.png` and, with `ffmpeg` on the
PATH, `throw.mp4`, the whole throw filmed side on.

**A run, start to finish.** We give each run its own folder with `--out` (`traj_opt` reuses a
folder without asking, so a new name for each experiment), then play and watch its best start:

```bash
python -m src.traj_opt --out docs/runs/my_run                       # solve the starts of optimization.yaml
cat docs/runs/my_run/best.json                                      # "best_start": the start to look at
python -m src.traj_opt --play docs/runs/my_run/start_02             # that start in MuJoCo physics: metrics, pictures
mjpython -m src.traj_opt --view docs/runs/my_run/start_02           # watch it at quarter speed, looping
python -m src.traj_opt --list docs/runs/my_run/start_02             # its knots: time, feet, loads
python -m src.traj_opt --export docs/runs/my_run/start_02 --knot 10 --out configs/waypoints/MY_POSE.json
```

<!-- removed with --warm (2026-12-13):
python -m src.traj_opt --warm docs/latest_put --out docs/runs/continued_put
A `--warm` start
adds a saved motion to the three cold starts. Its poses are resampled on the current grid, its phase
durations are preserved within the current bounds, and its forces and torques are refitted for the
current model. -->

The three starts of `optimization.yaml` (three guesses at how long each phase lasts; the solver
then chooses the durations) solve in parallel; `tail -f docs/runs/my_run/start_00/ipopt.round1.txt`
follows one. `best.json` picks, among the starts that meet every constraint and are trusted between
knots, the one that throws farthest (for a target distance, the one with the least torque effort).
E2 uses keyframe and input-smoothness guidance in its early continuation rounds, no duration
penalties, and only integrated squared normalized torque in the final round. Failed target-distance
replays remain diagnostic runs, not validated results.

<details>
<summary>What a run folder holds</summary>

| File | What it holds |
| --- | --- |
| `best.json` | every start's distance, release time, objective and worst constraint violations; the best start |
| `start_XX/plan.npz` | the plan: knot times, poses, velocities, torques, floor and cradle forces, the release knot |
| `start_XX/summary.json` | the plan's release and landing, each phase's duration and saturated motors, keyframe gaps, violations |
| `start_XX/config.yaml` | the whole config it was solved with (`--config` it to solve the same again) |
| `start_XX/cradle.json` | the hand's cradle, measured from the pilot's physical hold |
| `start_XX/ipopt.roundN.txt` | IPOPT's log of round N |
| `start_XX/metrics.json`, `rollout.npz` | after `--play`: what the physics did (release, landing, tracking, fell or stood, feet in the circle, a touch of the shot after release) and its frames |
| `start_XX/filmstrip.png`, `plan_filmstrip.png`, `throw.mp4` | after `--play`: stills of the physics rollout, stills of the plan itself, the whole rollout |
| `start_XX/candidates/`, `candidate_selection.json` | after `--play-candidates`: every plan the start kept, each replayed, and which one the start folder now holds |

</details>

`--view` replays `rollout.npz` (if `--play` has not made one, it runs the physics first, without
pictures), so the viewer shows exactly the throw that `metrics.json` measured. The red disk on the
floor marks where the shot first landed, the point the throw is measured from. `--list` prints
every knot of the plan, and `--export` writes one knot as a pose file (feet where the plan has
them, balance solve on), e.g. to start the next solve from where the optimizer put the feet.

<!-- a filmstrip of the reported E1 100 % throw could go here (--play on its start draws one; the replays of run_experiments.sh film only); docs/latest_put/filmstrip.png is the 2026-11-26 put of the 7.26 kg shot (3.93 m) -->



<!-- ## We gots to fix the stuff below onwards -->
## The shot in the hand: the contact model
<!-- ### What was wrong -->
<!-- ### The mechanism that was wrong earlier on

The old shot was welded to the wrist. Its collision mask excluded robot geometry,
so even the hand's existing collision meshes could not push it back. The starting
shot intersected several hand parts; the standing-technique starting pose also
placed it inside the torso. A weld can preserve an impossible relative pose and
cannot model a physical grasp. Historical plots and distance fixtures from that
model are not evidence of contact-valid throws. -->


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
  over 60 ms (`release.finger_open_s`), starting 5 ms early (`release.open_lead_s`).
  No shot position, velocity, applied force or collision mask changes at release. Actual separation is recorded when the
  shot is more than 1 mm from all right-hand collision surfaces. Separation
  before opening is `grip_loss`.

<details>
<summary>Numerical tolerance, failure handling, and inspecting a hold</summary>

### Numerical tolerance and failure handling

MuJoCo uses compliant contact, not exact mathematical nonpenetration. The model
uses a 0.5 ms nominal timestep, an elliptic friction cone, Newton solving,
`solref="0.001 1"`, `solimp="0.99 0.9999 0.001 0.5 2"` and a 0.5 mm contact
margin for the shot (its landing on the floor uses a softer contact, `solref="0.002 4"`, with
rolling resistance, so it stops instead of rolling on for metres). The initial placement respects that margin to avoid an artificial
repulsive impulse from spawning inside the contact layer. Friction coefficients
are modeling assumptions, not experimentally calibrated hand/shot material data.

Every accepted integration substep checks actual shot contact distances. The
maximum permitted penetration is **1 mm** into the robot and **10 mm** into the floor
(`shot_contact.max_penetration_m` and `max_floor_penetration_m` in
[configs/controller/default.json](configs/controller/default.json)). Motion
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
python run_shotput.py --config configs/waypoints/the_pilot.json --headless --duration 1 \
  --render --snapshot-times 0 0.5 1 --output-dir /tmp/shot-contact-hold

# Interactive inspection on macOS; P to run, N for one nominal physics step.
mjpython run_shotput.py --config configs/waypoints/the_pilot.json --paused
```

`metrics.json` reports the shot dimensions, maximum total/robot penetration,
validity/error, maximum substeps, the release reason and separation time, the
peak foot force, and the standing and front-foot checks. `telemetry.npz` adds
per-step penetration maxima, hand contact counts and normal forces. Snapshots
and viewer overlays report measured contact status. A pose that loses the shot
shows it: the physics must expose that failure rather than keeping the ball
attached artificially.

</details>


<!-- we now have finished talking about the shot/hand contact model and everything related to it 
that was earlier present in the shot_contact.md file -->

## The Source Code

<!-- ### shot.py
i see that we have the ballistics in shot.py. what is it good for? absolutely nothing.

it will help compute the distance travelled, the horizontal distance and everything... 
easy peasy... 9th grade physics. nothing fancy. let's move on.

### kinematics.py

here we talk about the kinematics that include joint indexing, the shot's position and velocity, CoM, and grounding a pose on its planted foot (with the other foot's toe touch).

### dynamics.py

here is the dynamics part: the feet's contact forces/GRF/CoP, each keyframe file's pose and the URDF joint speed limits for the trajectory optimization, and the path timing (TOPP-RA) through the keyframes.


### controller.py

this one stiches together all the pieces we have talked about yet. 
it makes use of the shot.py file we just talked about. -->

Each file of the code, what to read it for, and when to change it:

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
| [dynamics.py](src/dynamics.py) | Floor forces and centre of pressure of a pose hold; for the trajectory optimization, the keyframe poses, their spline path and the URDF speed limits | Inspect ground reaction forces or change the initial guess's path |
| [shot.py](src/shot.py) | Free-flight equations, landing/angle prediction | Compare releases or improve impact measurement |
| [traj_opt.py](src/traj_opt.py) | The whole-body trajectory optimization and its CLI | Change the optimization problem |
| [playback.py](src/playback.py) | Physics playback of a solved throw, its knots, the pose-file export | Change how a plan is followed in physics |
| [traj_gen.py](src/traj_gen.py) | E0, a put by the right arm alone, the rest of the body held ([how it works](docs/e0_trajectory_generation.md)) | Compare the whole-body throw with an arm-only one |
| [visualization.py](src/visualization.py) | Viewer, body/hand snapshots, inspection times | Add cameras, overlays, checkpoints |
| [inspect_h1.py](src/inspect_h1.py) | Model audit, URDF limits | Investigate limits, masses, axes, indexing |
| [utils.py](src/utils.py) | Rotations and headings, mesh vertices, the min-jerk blend, the camera and offscreen frames | Add a helper more than one file needs |
| [waypoint_explorer.py](waypoint_explorer.py) | The browser editor of the keyframe pose files | Change a pose's joint angles by eye |


The loop is: **choose target → compute torques → clip to limits → advance MuJoCo → record the actual result**. A target angle is not guaranteed to be reached, especially during fast motion or saturation.

The controller holds a pose with `tau = kp * angle_error + kd * speed_error + feedforward` (the balance solve's static torques), followed by a CoM-based ankle correction. It does not solve a constrained whole-body inverse-dynamics/contact-force optimization; the finish of the physics playback does (src/playback.py).

The tests are in `tests/`, one file per part: `python -m unittest discover -s tests` runs all 162,
and while we change one part we run only its file, e.g. `python -m unittest tests.test_traj_opt`.



## Your own poses

The keyframe pose files are in [configs/waypoints/](configs/waypoints/). The
[config guide](configs/README.md) shows how to make your own (copy one, or start one in the
Waypoint Explorer in the browser), preview it in the viewer and test that it stands, and it covers
the file format, inheritance, the balance solve, the viewer's keys and saved runs.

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

## Credits

- The Unitree H1-2 model ([assets/h1_2_description/](assets/h1_2_description/), and the robot in our
  scene) is from Unitree Robotics' [unitree_ros](https://github.com/unitreerobotics/unitree_ros), under
  its BSD 3-Clause license ([assets/h1_2_description/LICENSE](assets/h1_2_description/LICENSE)).
- We posed the keyframes in the [ERMINE robot viewer](https://guillaumemingant.github.io/ERMINE-Robot_Viewer/).
- The shot, the circle, the stop board and the sector follow the
  [World Athletics Competition and Technical Rules](https://worldathletics.org/download/download?filename=9bc01db7-f30e-4929-8888-c3db9016f3ed.pdf&urlslug=C1.1+%26+C2.1+-+Competition+Rules+%26+Technical+Rules).
- The target-distance objective (a given distance with the least effort) follows J. H. Kim,
  "Optimization of throwing motion planning for whole-body humanoid mechanism: Sidearm and maximum
  distance", *Mechanism and Machine Theory* 46 (2011) 438–453.
- Built on [MuJoCo](https://mujoco.org) and [IPOPT](https://github.com/coin-or/Ipopt) (through
  [cyipopt](https://github.com/mechmotum/cyipopt)), with NumPy, SciPy and Matplotlib.

By Dheeraj Dhillon and Danny Bader, for CS 580 Intelligent Robotics at the University of
Wisconsin–Madison, fall 2026. Our code is under the [MIT License](LICENSE).
