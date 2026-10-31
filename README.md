# Unitree H1-2 Shotputting Humanoid in MuJoCo (CS580 Final Project)

Model-based whole-body simulation, **51-DOF dexterous hand** kinematic/dynamic analysis, ballistic release planning, **Olympic Glide** whole-body control, and **physics-in-the-loop trajectory optimization** for the **Unitree H1-2** humanoid performing the **7.26 kg (16 lb) men's shot put** in **MuJoCo**.

---

## Key Highlights & Experimental Progression

| Mode / Strategy | Active DOFs | Release Speed $\|v_0\|$ | Launch Angle $\theta_0$ | Flight Distance $d_{\text{flight}}$ | Total Circle Distance $d_{\text{origin}}$ | Gain vs. Arm-Only | Standing / Legal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Pelvis-Supported (`pelvis_supported`)** | 51 (base welded) | $2.457\text{ m/s}$ | $43.72^\circ$ | $1.389\text{ m}$ | $1.763\text{ m}$ | — | Welded |
| **2. Free-Base Standing Balance (`balance`)** | 51 (free base) | $0.000\text{ m/s}$ | — | — | — | — | PASS ($z=1.001\text{ m}$) |
| **3. Stationary Arm-Only (`arm_only`)** | 51 (free base) | $2.042\text{ m/s}$ | $39.52^\circ$ | $1.115\text{ m}$ | $1.452\text{ m}$ | Baseline | PASS / Legal |
| **4. Stationary Full-Body (`full_body`)** | 51 (free base) | $2.529\text{ m/s}$ | $36.75^\circ$ | $1.520\text{ m}$ | $1.900\text{ m}$ | **+30.8%** | PASS / Legal |
| **5. Olympic Glide (`glide`)** | 51 (free base) | $2.770\text{ m/s}$ | $25.69^\circ$ | $1.752\text{ m}$ | $2.953\text{ m}$ | **+103.3%** | PASS / Legal |
| **6. Optimized Olympic Glide (`optimized_glide`)** | **51 (free base)** | **$3.013\text{ m/s}$** | **$16.80^\circ$** | **$1.887\text{ m}$** | **$3.354\text{ m}$** | **+130.9%** | **PASS / Legal** |

- **Full 51-DOF Unitree H1-2 with 24 Dexterous Finger Actuators (`h1_2.xml`)**:
  - Includes all 26 hand/finger STL meshes (`L_hand_base_link.STL`..`link22_R.STL`) and 24 revolute finger joints (`12` per hand, $\pm 1\text{ N}\cdot\text{m}$ torque limits) alongside the 27 body actuators (`nq=65, nv=63, nu=51`, robot mass `67.368 kg`, total system mass `74.628 kg` with the `7.26 kg` shot).
  - The 5 right-hand fingers cup around the $7.26\text{ kg}$ brass sphere near the right neck/clavicle during the crouch and glide (`0.72 rad` finger flexion + `0.55 rad` thumb opposition) and snap open (`0.10 rad`) at the exact millisecond of `<weld>` release.
- **Overcoming the $\pm 18\text{ N}\cdot\text{m}$ Elbow Torque Bottleneck via the Olympic Glide + Kinetic Whip**:
  - Because `right_elbow_joint` is physically limited to $\pm 18\text{ N}\cdot\text{m}$ while `right_shoulder_pitch_joint` has $\pm 40\text{ N}\cdot\text{m}$ and the lower-body hips/knees/torso have $200\text{--}300\text{ N}\cdot\text{m}$, our Olympic Glide controller pre-accelerates the composite Center of Mass forward across the $2.135\text{ m}$ IAAF circle (Phase 1) before firing a sequential proximal-to-distal leg extension, $200\text{ N}\cdot\text{m}$ torso yaw whip, shoulder drive, elbow extension, and wrist/finger snap (Phase 2).

---

## Directory Structure

```text
shotputter/
├── assets/
│   ├── h1_2_description/               # Official Unitree H1-2 MJCF, URDF, and STL meshes
│   │   ├── h1_2.xml                    # Full 51-DOF dexterous hand MJCF (nq=58, nv=57, nu=51, mass=67.368 kg)
│   │   ├── h1_2_handless.xml           # 27-DOF handless MJCF (nq=34, nv=33, nu=27, mass=66.984 kg)
│   │   └── h1_2_handless.urdf          # Official URDF with joint velocity limits
│   └── h1_2_shotput_scene.xml          # 51-DOF shot put arena MJCF (H1-2 + 24 finger DOFs + 7.26 kg shot + weld + IAAF circle)
├── src/
│   ├── __init__.py
│   ├── kinematics_dynamics.py          # 51-DOF M(q), C(q,qdot), spatial Jacobians J_p(q), velocity decomposition, CoM & GRF/CoP
│   ├── ballistics.py                   # Projectile flight equations, height-adjusted optimal launch angle, landing prediction
│   ├── controller.py                   # 51-DOF Whole-body PD + Jacobian gravity compensation + Olympic Glide & finger snap control
│   └── trajectory_optimizer.py         # Physics-in-the-loop trajectory optimizer over 12D glide & release parameters
├── docs/
│   ├── h1_2_model_audit.json           # Complete mathematical & hardware audit of the 51-DOF and 27-DOF H1-2 models
│   ├── baseline_experiments.json       # Quantitative metrics across all 6 experimental modes + Jacobian velocity decomposition
│   ├── optimization_results.json       # Full convergence trace and optimal parameters from ShotPutTrajectoryOptimizer
│   ├── shotput_baseline_comparison.png # 4-panel trajectory, speed, actuator torque, and balance comparison across 4 throw modes
│   ├── glide_optimization_analysis.png # 4-panel optimizer convergence, Jacobian velocity decomposition, IAAF circle map & GRFs
│   ├── shotput_sequence_keyframes.png  # 5-frame offscreen render of the 3.35 m Optimized Olympic Glide throw
│   └── glide_sequence_keyframes.png    # 10-panel whole-body + close-up dexterous hand/finger release visual sequence
├── proposal/
│   ├── cs580_proposal.tex              # Original user proposal file (untouched)
│   ├── cs580_proposal_mujoco_ai.tex    # Separate AI-drafted proposal covering 51-DOF H1-2, Olympic Glide & Trajectory Optimization
│   └── cs580_proposal_mujoco_ai.pdf    # Compiled PDF proposal
├── inspect_h1.py                       # Phase 1: Mathematical & hardware audit script for Unitree H1-2 (51-DOF & 27-DOF)
├── run_shotput.py                      # Main simulation, optimization & experiment runner (headless & interactive mjpython viewer)
└── requirements.txt                    # Locked Python virtual environment dependencies
```

---

## Quick Start Commands (macOS)

1. **Inspect & Audit the 51-DOF Unitree H1-2 Model:**
   ```bash
   ../.venv/bin/python inspect_h1.py
   ```

2. **Run Headless 6-Mode Experiment Suite, Trajectory Optimization & Plot Generation:**
   ```bash
   ../.venv/bin/python run_shotput.py --headless --mode compare
   ```

3. **Launch Interactive 3D MuJoCo Viewer on macOS (`mjpython` required for `launch_passive`):**
   ```bash
   # Watch the 3.35 m Trajectory-Optimized Olympic Glide throw with dexterous fingers:
   ../.venv/bin/mjpython run_shotput.py --mode optimized_glide
   ```
   *(Other modes: `--mode glide`, `--mode full_body`, `--mode arm_only`, `--mode balance`, `--mode pelvis_supported`)*
