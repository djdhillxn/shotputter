# Unitree H1-2 Shotputting Humanoid in MuJoCo (CS580 Final Project)

Model-based whole-body simulation, kinematic/dynamic analysis, ballistic release planning, and trajectory control for the **Unitree H1-2** humanoid performing the **7.26 kg (16 lb) men's shot put** in **MuJoCo**.

---

## Directory Structure

```text
shotputter/
├── assets/
│   ├── h1_2_description/           # Official Unitree H1-2 MJCF, URDF, and STL meshes (sparse checkout from unitree_ros)
│   │   ├── h1_2_handless.xml       # Clean 27-DOF body MJCF (nq=34, nv=33, nu=27, mass=66.984 kg)
│   │   ├── h1_2.xml                # Full 51-DOF dexterous hand MJCF (nq=58, nv=57, nu=51, mass=67.368 kg)
│   │   └── h1_2_handless.urdf      # Official URDF with joint velocity limits
│   └── h1_2_shotput_scene.xml      # Custom shot put arena MJCF (H1-2 + 7.26 kg shot + switchable weld + IAAF circle)
├── src/
│   ├── __init__.py
│   ├── kinematics_dynamics.py      # M(q), C(q,qdot), spatial Jacobians J_p(q), composite CoM, GRF & CoP/ZMP
│   ├── ballistics.py               # Projectile flight equations, height-adjusted optimal launch angle, landing prediction
│   └── controller.py               # Whole-body PD + Jacobian gravity compensation + CoM ankle/hip balance + quintic throw planner
├── docs/
│   ├── h1_2_model_audit.json       # Complete mathematical & physical audit of the H1-2 model
│   ├── baseline_experiments.json   # Quantitative metrics comparing Arm-Only vs. Full-Body throws
│   ├── shotput_baseline_comparison.png # 4-panel trajectory, speed, actuator torque, and balance plot
│   └── shotput_sequence_keyframes.png  # 5-frame offscreen render of the H1-2 shot put throw
├── proposal/
│   ├── cs580_proposal.tex          # Original user proposal file (untouched)
│   ├── cs580_proposal_mujoco_ai.tex # Separate 1-page AI-drafted proposal for H1-2 + MuJoCo
│   └── cs580_proposal_mujoco_ai.pdf # Compiled 1-page PDF proposal
├── inspect_h1.py                   # Phase 1: Mathematical & hardware audit script for Unitree H1-2
├── run_shotput.py                  # Main simulation & experiment runner (headless & interactive mjpython viewer)
└── requirements.txt                # Locked Python virtual environment dependencies
```

---

## Quick Start Commands (macOS)

1. **Inspect & Audit the Unitree H1-2 Model:**
   ```bash
   ../.venv/bin/python inspect_h1.py
   ```

2. **Run Headless Baseline Experiments & Generate Plots/Renders:**
   ```bash
   MPLCONFIGDIR=/tmp ../.venv/bin/python run_shotput.py --headless --mode compare
   ```

3. **Launch Interactive 3D MuJoCo Viewer on macOS (`mjpython` required for `launch_passive`):**
   ```bash
   ../.venv/bin/mjpython run_shotput.py --mode full_body
   ```
   *(Other modes: `--mode arm_only`, `--mode balance`, `--mode pelvis_supported`)*
