# Unitree H1-2 MuJoCo Model Audit & Reference Manual: `h1_2.xml`

## 1. Executive Summary & Model Overview

- **Generalized Positions (`nq`)**: 58 (1 free joints, 51 hinges)
- **Generalized Velocities (`nv`)**: 57 (6 velocities per free joint, 1 per hinge)
- **Actuated DOFs (`nu`)**: 51
- **Rigid Bodies (`nbody`)**: 53 (including worldbody)
- **Geometries (`ngeom`)**: 104 (49 collision-enabled, 55 visual-only)
- **Default Timestep (`dt`)**: 0.0020 s (500 Hz)
- **Gravity Vector**: `[0.0, 0.0, -9.81]` m/s²
- **Total Robot Mass**: 67.3676 kg
- **Robot + hypothetical shot (7.26 kg)**: 74.6276 kg
- **Whole-Body CoM (at `qpos0`)**: `[+0.0126, +0.0007, +0.9410]` m
- **Right Wrist Pos (at `qpos0`)**: `[+0.2340, -0.2095, +1.1250]` m
- **`M(q)` Condition Number**: `4.52e+08`
- **Initial Contacts at `qpos0`**: 3

## 2. Model Comparison: Dexterous Hands vs Handless

| Model File | Positions (`nq`) | Velocities (`nv`) | Actuators (`nu`) | Bodies (`nbody`) | Mass (kg) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `h1_2.xml` (Full Dexterous Hands) | 58 | 57 | 51 | 53 | 67.368 kg |
| `h1_2_handless.xml` (Handless) | 34 | 33 | 27 | 29 | 66.984 kg |

## 3. Body Mass & Inertia Breakdown

| ID | Body Name | Parent | Mass (kg) | Subtree (kg) | Diag Inertia $[I_{xx}, I_{yy}, I_{zz}]$ (kg·m²) |
| ---: | :--- | :--- | ---: | ---: | :--- |
| 1 | `pelvis` | `world` | 5.9830 | 67.3676 | `[0.05316, 0.04917, 0.00903]` |
| 2 | `left_hip_yaw_link` | `pelvis` | 2.8290 | 15.3990 | `[0.00574, 0.00455, 0.00349]` |
| 3 | `left_hip_pitch_link` | `left_hip_yaw_link` | 2.9200 | 12.5700 | `[0.00561, 0.00445, 0.00385]` |
| 4 | `left_hip_roll_link` | `left_hip_pitch_link` | 4.9620 | 9.6500 | `[0.04802, 0.04628, 0.00887]` |
| 5 | `left_knee_link` | `left_hip_roll_link` | 3.8390 | 4.6880 | `[0.03910, 0.03896, 0.00501]` |
| 6 | `left_ankle_pitch_link` | `left_knee_link` | 0.1020 | 0.8490 | `[0.00002, 0.00002, 0.00001]` |
| 7 | `left_ankle_roll_link` | `left_ankle_pitch_link` | 0.7470 | 0.7470 | `[0.00359, 0.00344, 0.00064]` |
| 8 | `right_hip_yaw_link` | `pelvis` | 2.8290 | 15.3990 | `[0.00574, 0.00455, 0.00349]` |
| 9 | `right_hip_pitch_link` | `right_hip_yaw_link` | 2.9200 | 12.5700 | `[0.00561, 0.00445, 0.00385]` |
| 10 | `right_hip_roll_link` | `right_hip_pitch_link` | 4.9620 | 9.6500 | `[0.04802, 0.04628, 0.00887]` |
| 11 | `right_knee_link` | `right_hip_roll_link` | 3.8390 | 4.6880 | `[0.03910, 0.03896, 0.00501]` |
| 12 | `right_ankle_pitch_link` | `right_knee_link` | 0.1020 | 0.8490 | `[0.00002, 0.00002, 0.00001]` |
| 13 | `right_ankle_roll_link` | `right_ankle_pitch_link` | 0.7470 | 0.7470 | `[0.00359, 0.00344, 0.00064]` |
| 14 | `torso_link` | `pelvis` | 17.7890 | 30.5866 | `[0.48731, 0.40963, 0.12784]` |
| 15 | `left_shoulder_pitch_link` | `torso_link` | 1.3270 | 6.3988 | `[0.00059, 0.00053, 0.00039]` |
| 16 | `left_shoulder_roll_link` | `left_shoulder_pitch_link` | 1.3930 | 5.0718 | `[0.00201, 0.00193, 0.00045]` |
| 17 | `left_shoulder_yaw_link` | `left_shoulder_roll_link` | 1.5050 | 3.6788 | `[0.00432, 0.00421, 0.00065]` |
| 18 | `left_elbow_link` | `left_shoulder_yaw_link` | 0.6910 | 2.1738 | `[0.00094, 0.00091, 0.00023]` |
| 19 | `left_wrist_roll_link` | `left_elbow_link` | 0.6830 | 1.4828 | `[0.00035, 0.00033, 0.00029]` |
| 20 | `left_wrist_pitch_link` | `left_wrist_roll_link` | 0.4840 | 0.7998 | `[0.00007, 0.00007, 0.00007]` |
| 21 | `left_wrist_yaw_link` | `left_wrist_pitch_link` | 0.2654 | 0.3158 | `[0.00085, 0.00072, 0.00022]` |
| 22 | `L_thumb_proximal_base` | `left_wrist_yaw_link` | 0.0019 | 0.0156 | `[0.00000, 0.00000, 0.00000]` |
| 23 | `L_thumb_proximal` | `L_thumb_proximal_base` | 0.0066 | 0.0137 | `[0.00000, 0.00000, 0.00000]` |
| 24 | `L_thumb_intermediate` | `L_thumb_proximal` | 0.0038 | 0.0071 | `[0.00000, 0.00000, 0.00000]` |
| 25 | `L_thumb_distal` | `L_thumb_intermediate` | 0.0033 | 0.0033 | `[0.00000, 0.00000, 0.00000]` |
| 26 | `L_index_proximal` | `left_wrist_yaw_link` | 0.0042 | 0.0088 | `[0.00000, 0.00000, 0.00000]` |
| 27 | `L_index_intermediate` | `L_index_proximal` | 0.0046 | 0.0046 | `[0.00000, 0.00000, 0.00000]` |
| 28 | `L_middle_proximal` | `left_wrist_yaw_link` | 0.0042 | 0.0093 | `[0.00000, 0.00000, 0.00000]` |
| 29 | `L_middle_intermediate` | `L_middle_proximal` | 0.0050 | 0.0050 | `[0.00000, 0.00000, 0.00000]` |
| 30 | `L_ring_proximal` | `left_wrist_yaw_link` | 0.0042 | 0.0088 | `[0.00000, 0.00000, 0.00000]` |
| 31 | `L_ring_intermediate` | `L_ring_proximal` | 0.0046 | 0.0046 | `[0.00000, 0.00000, 0.00000]` |
| 32 | `L_pinky_proximal` | `left_wrist_yaw_link` | 0.0042 | 0.0078 | `[0.00000, 0.00000, 0.00000]` |
| 33 | `L_pinky_intermediate` | `L_pinky_proximal` | 0.0036 | 0.0036 | `[0.00000, 0.00000, 0.00000]` |
| 34 | `right_shoulder_pitch_link` | `torso_link` | 1.3270 | 6.3988 | `[0.00059, 0.00053, 0.00039]` |
| 35 | `right_shoulder_roll_link` | `right_shoulder_pitch_link` | 1.3930 | 5.0718 | `[0.00201, 0.00193, 0.00045]` |
| 36 | `right_shoulder_yaw_link` | `right_shoulder_roll_link` | 1.5050 | 3.6788 | `[0.00432, 0.00421, 0.00065]` |
| 37 | `right_elbow_link` | `right_shoulder_yaw_link` | 0.6910 | 2.1738 | `[0.00094, 0.00091, 0.00023]` |
| 38 | `right_wrist_roll_link` | `right_elbow_link` | 0.6830 | 1.4828 | `[0.00035, 0.00033, 0.00029]` |
| 39 | `right_wrist_pitch_link` | `right_wrist_roll_link` | 0.4840 | 0.7998 | `[0.00007, 0.00007, 0.00007]` |
| 40 | `right_wrist_yaw_link` | `right_wrist_pitch_link` | 0.2654 | 0.3158 | `[0.00085, 0.00072, 0.00022]` |
| 41 | `R_thumb_proximal_base` | `right_wrist_yaw_link` | 0.0019 | 0.0156 | `[0.00000, 0.00000, 0.00000]` |
| 42 | `R_thumb_proximal` | `R_thumb_proximal_base` | 0.0066 | 0.0137 | `[0.00000, 0.00000, 0.00000]` |
| 43 | `R_thumb_intermediate` | `R_thumb_proximal` | 0.0038 | 0.0071 | `[0.00000, 0.00000, 0.00000]` |
| 44 | `R_thumb_distal` | `R_thumb_intermediate` | 0.0033 | 0.0033 | `[0.00000, 0.00000, 0.00000]` |
| 45 | `R_index_proximal` | `right_wrist_yaw_link` | 0.0042 | 0.0088 | `[0.00000, 0.00000, 0.00000]` |
| 46 | `R_index_intermediate` | `R_index_proximal` | 0.0046 | 0.0046 | `[0.00000, 0.00000, 0.00000]` |
| 47 | `R_middle_proximal` | `right_wrist_yaw_link` | 0.0042 | 0.0093 | `[0.00000, 0.00000, 0.00000]` |
| 48 | `R_middle_intermediate` | `R_middle_proximal` | 0.0050 | 0.0050 | `[0.00000, 0.00000, 0.00000]` |
| 49 | `R_ring_proximal` | `right_wrist_yaw_link` | 0.0042 | 0.0088 | `[0.00000, 0.00000, 0.00000]` |
| 50 | `R_ring_intermediate` | `R_ring_proximal` | 0.0046 | 0.0046 | `[0.00000, 0.00000, 0.00000]` |
| 51 | `R_pinky_proximal` | `right_wrist_yaw_link` | 0.0042 | 0.0078 | `[0.00000, 0.00000, 0.00000]` |
| 52 | `R_pinky_intermediate` | `R_pinky_proximal` | 0.0036 | 0.0036 | `[0.00000, 0.00000, 0.00000]` |

## 4. Joint & Actuator Limits, Velocity Bounds, and Peak Mechanical Power

| ID | Joint Name | Axis | Range (rad) | Range (deg) | Max $\tau$ (N·m) | Max Vel (rad/s) | Peak Power (W) | ActFrcLim |
| ---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| 0 | `floating_base_joint` | `6-DOF` | `unlimited` | `unlimited` | `0.0 (unact.)` | `N/A` | `N/A` | `False` |
| 1 | `left_hip_yaw_joint` | `[+0,+0,+1]` | `[ -0.43,  +0.43]` | `[ -24.6°,  +24.6°]` | ±200.0 | 23.0 | 4600.0 | `True` |
| 2 | `left_hip_pitch_joint` | `[+0,+1,+0]` | `[ -3.14,  +2.50]` | `[-179.9°, +143.2°]` | ±200.0 | 23.0 | 4600.0 | `True` |
| 3 | `left_hip_roll_joint` | `[+1,+0,+0]` | `[ -0.43,  +3.14]` | `[ -24.6°, +179.9°]` | ±200.0 | 23.0 | 4600.0 | `True` |
| 4 | `left_knee_joint` | `[+0,+1,+0]` | `[ -0.12,  +2.19]` | `[  -6.9°, +125.5°]` | ±300.0 | 14.0 | 4200.0 | `True` |
| 5 | `left_ankle_pitch_joint` | `[+0,+1,+0]` | `[ -0.90,  +0.52]` | `[ -51.4°,  +30.0°]` | ±60.0 | 9.0 | 540.0 | `True` |
| 6 | `left_ankle_roll_joint` | `[+1,+0,+0]` | `[ -0.26,  +0.26]` | `[ -15.0°,  +15.0°]` | ±40.0 | 9.0 | 360.0 | `True` |
| 7 | `right_hip_yaw_joint` | `[+0,+0,+1]` | `[ -0.43,  +0.43]` | `[ -24.6°,  +24.6°]` | ±200.0 | 23.0 | 4600.0 | `True` |
| 8 | `right_hip_pitch_joint` | `[+0,+1,+0]` | `[ -3.14,  +2.50]` | `[-179.9°, +143.2°]` | ±200.0 | 23.0 | 4600.0 | `True` |
| 9 | `right_hip_roll_joint` | `[+1,+0,+0]` | `[ -3.14,  +0.43]` | `[-179.9°,  +24.6°]` | ±200.0 | 23.0 | 4600.0 | `True` |
| 10 | `right_knee_joint` | `[+0,+1,+0]` | `[ -0.12,  +2.19]` | `[  -6.9°, +125.5°]` | ±300.0 | 14.0 | 4200.0 | `True` |
| 11 | `right_ankle_pitch_joint` | `[+0,+1,+0]` | `[ -0.90,  +0.52]` | `[ -51.4°,  +30.0°]` | ±60.0 | 9.0 | 540.0 | `True` |
| 12 | `right_ankle_roll_joint` | `[+1,+0,+0]` | `[ -0.26,  +0.26]` | `[ -15.0°,  +15.0°]` | ±40.0 | 9.0 | 360.0 | `True` |
| 13 | `torso_joint` | `[+0,+0,+1]` | `[ -2.35,  +2.35]` | `[-134.6°, +134.6°]` | ±200.0 | 23.0 | 4600.0 | `True` |
| 14 | `left_shoulder_pitch_joint` | `[+0,+1,+0]` | `[ -3.14,  +1.57]` | `[-179.9°,  +90.0°]` | ±40.0 | 9.0 | 360.0 | `True` |
| 15 | `left_shoulder_roll_joint` | `[+1,+0,+0]` | `[ -0.38,  +3.40]` | `[ -21.8°, +194.8°]` | ±40.0 | 9.0 | 360.0 | `True` |
| 16 | `left_shoulder_yaw_joint` | `[+0,+0,+1]` | `[ -2.66,  +3.01]` | `[-152.4°, +172.5°]` | ±18.0 | 20.0 | 360.0 | `True` |
| 17 | `left_elbow_joint` | `[+0,+1,+0]` | `[ -0.95,  +3.18]` | `[ -54.4°, +182.2°]` | ±18.0 | 20.0 | 360.0 | `True` |
| 18 | `left_wrist_roll_joint` | `[+1,+0,+0]` | `[ -3.01,  +2.75]` | `[-172.5°, +157.6°]` | ±19.0 | 31.4 | 596.6 | `True` |
| 19 | `left_wrist_pitch_joint` | `[+0,+1,+0]` | `[ -0.46,  +0.46]` | `[ -26.5°,  +26.5°]` | ±19.0 | 31.4 | 596.6 | `True` |
| 20 | `left_wrist_yaw_joint` | `[+0,+0,+1]` | `[ -1.27,  +1.27]` | `[ -72.8°,  +72.8°]` | ±19.0 | 31.4 | 596.6 | `True` |
| 21 | `L_thumb_proximal_yaw_joint` | `[+0,+0,+1]` | `[ -0.10,  +1.30]` | `[  -5.7°,  +74.5°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 22 | `L_thumb_proximal_pitch_joint` | `[+0,+0,-1]` | `[ -0.10,  +0.60]` | `[  -5.7°,  +34.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 23 | `L_thumb_intermediate_joint` | `[+0,+0,-1]` | `[ +0.00,  +0.80]` | `[  +0.0°,  +45.8°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 24 | `L_thumb_distal_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.20]` | `[  +0.0°,  +68.8°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 25 | `L_index_proximal_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 26 | `L_index_intermediate_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 27 | `L_middle_proximal_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 28 | `L_middle_intermediate_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 29 | `L_ring_proximal_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 30 | `L_ring_intermediate_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 31 | `L_pinky_proximal_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 32 | `L_pinky_intermediate_joint` | `[+0,+0,-1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 33 | `right_shoulder_pitch_joint` | `[+0,+1,+0]` | `[ -3.14,  +1.57]` | `[-179.9°,  +90.0°]` | ±40.0 | 9.0 | 360.0 | `True` |
| 34 | `right_shoulder_roll_joint` | `[+1,+0,+0]` | `[ -3.40,  +0.38]` | `[-194.8°,  +21.8°]` | ±40.0 | 9.0 | 360.0 | `True` |
| 35 | `right_shoulder_yaw_joint` | `[+0,+0,+1]` | `[ -3.01,  +2.66]` | `[-172.5°, +152.4°]` | ±18.0 | 20.0 | 360.0 | `True` |
| 36 | `right_elbow_joint` | `[+0,+1,+0]` | `[ -0.95,  +3.18]` | `[ -54.4°, +182.2°]` | ±18.0 | 20.0 | 360.0 | `True` |
| 37 | `right_wrist_roll_joint` | `[+1,+0,+0]` | `[ -2.75,  +3.01]` | `[-157.6°, +172.5°]` | ±19.0 | 31.4 | 596.6 | `True` |
| 38 | `right_wrist_pitch_joint` | `[+0,+1,+0]` | `[ -0.46,  +0.46]` | `[ -26.5°,  +26.5°]` | ±19.0 | 31.4 | 596.6 | `True` |
| 39 | `right_wrist_yaw_joint` | `[+0,+0,+1]` | `[ -1.27,  +1.27]` | `[ -72.8°,  +72.8°]` | ±19.0 | 31.4 | 596.6 | `True` |
| 40 | `R_thumb_proximal_yaw_joint` | `[+0,+0,-1]` | `[ -0.10,  +1.30]` | `[  -5.7°,  +74.5°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 41 | `R_thumb_proximal_pitch_joint` | `[+0,+0,+1]` | `[ -0.10,  +0.60]` | `[  -5.7°,  +34.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 42 | `R_thumb_intermediate_joint` | `[+0,+0,+1]` | `[ +0.00,  +0.80]` | `[  +0.0°,  +45.8°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 43 | `R_thumb_distal_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.20]` | `[  +0.0°,  +68.8°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 44 | `R_index_proximal_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 45 | `R_index_intermediate_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 46 | `R_middle_proximal_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 47 | `R_middle_intermediate_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 48 | `R_ring_proximal_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 49 | `R_ring_intermediate_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 50 | `R_pinky_proximal_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |
| 51 | `R_pinky_intermediate_joint` | `[+0,+0,+1]` | `[ +0.00,  +1.70]` | `[  +0.0°,  +97.4°]` | ±1.0 | 0.5 | 0.5 | `True` |

### Anatomical Joint Subsystem Index (51 Actuated DOFs)

- **Left Leg (Joints 1–6, 6 DOFs)**: `left_hip_yaw` (1), `left_hip_pitch` (2), `left_hip_roll` (3), `left_knee` (4), `left_ankle_pitch` (5), `left_ankle_roll` (6)
- **Right Leg (Joints 7–12, 6 DOFs)**: `right_hip_yaw` (7), `right_hip_pitch` (8), `right_hip_roll` (9), `right_knee` (10), `right_ankle_pitch` (11), `right_ankle_roll` (12)
- **Torso / Waist (Joint 13, 1 DOF)**: `torso_joint` (13)
- **Left Arm (Joints 14–20, 7 DOFs)**: `left_shoulder_pitch` (14), `left_shoulder_roll` (15), `left_shoulder_yaw` (16), `left_elbow` (17), `left_wrist_roll` (18), `left_wrist_pitch` (19), `left_wrist_yaw` (20)
- **Left Dexterous Hand (Joints 21–32, 12 DOFs)**: Thumb (21–24), Index (25–26), Middle (27–28), Ring (29–30), Pinky (31–32)
- **Right Arm (Joints 33–39, 7 DOFs)**: `right_shoulder_pitch` (33), `right_shoulder_roll` (34), `right_shoulder_yaw` (35), `right_elbow` (36), `right_wrist_roll` (37), `right_wrist_pitch` (38), `right_wrist_yaw` (39)
- **Right Dexterous Hand (Joints 40–51, 12 DOFs)**: Thumb (40–43), Index (44–45), Middle (46–47), Ring (48–49), Pinky (50–51)

## 5. Critical Actuator & Collision Audit Findings

1. **Joint-Level Actuator Force Clamping (`jnt_actfrclimited`)**: **ENABLED on all 51 joints**
   - Because `<compiler autolimits="true"/>` is set and each `<joint>` defines `actuatorfrcrange`, MuJoCo clamps total actuator torque per joint to `jnt_actfrcrange`.
2. **Direct `<motor>` Control Clamping (`actuator_ctrllimited`)**: **FALSE on raw <motor> tags (clamped at joint level instead)**
   - *Note*: While `jnt_actfrclimited` clamps the net actuator force applied to the joint, adding explicit `ctrlrange` to `<motor>` tags in our custom scene MJCF is best practice so `model.actuator_ctrlrange` can be queried directly by controllers and optimizers.
3. **Joint Damping / Armature / Frictionless Defaults**: `damping = 0.0`, `armature = 0.0`
   - Official MJCF sets zero passive damping and zero rotor armature (`armature=0`). For high-force 7.26 kg shot put manipulation and stiff PD standing control, adding realistic rotor armature and joint damping improves numerical conditioning of $M(q)$.
4. **Foot Support Geometry & Initial Pelvis Height**:
   - **Foot dimensions**: length = 26.00 cm (world $x$ in `[-0.086, +0.174]` m), width = 8.60 cm
   - **Double-support polygon at $q=0$**: $x$ in `[-0.086, +0.174]` m, $y$ in `[-0.206, +0.206]` m (stance width = 41.2 cm)
   - **Foot sole elevation**: At initial pelvis $z = 1.0300$ m (`qpos0`), foot sole minimum world $z = +0.0018$ m (1.8 mm above floor).
   - **Exact standing pelvis height**: Straight legs ($q=0$) requires pelvis height $z = 1.0282$ m.

---
*Report generated by `python -m src.inspect_h1`*

