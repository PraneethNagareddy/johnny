# johnny-design: the robot model

The geometry, masses and joints of Johnny as **MuJoCo MJCF** files and **STL meshes**. These are the files the
simulation (`johnny-rl`), the on-robot self-collision check (`johnny-core`) and the 3D view in `johnny-studio` load.

![Johnny, four views](images/johnny_overview.png)

| Front | Side | Top |
|---|---|---|
| ![front](images/johnny_front.png) | ![side](images/johnny_side.png) | ![top](images/johnny_top_down.png) |

## Contents

| Path | What |
|---|---|
| `mjcf/johnny_e1.xml` | **The current robot model** (2.06 kg, all electronics). Every current policy is trained on it. |
| `mjcf/johnny_with_electronics.xml` | The raw MJCF from the CAD export (ACDC4Robot plugin), before the sim fixes. |
| `mjcf/johnny_e2.xml` | e1 with the knee range raised to 1.70 rad (97°, the mechanical limit with 1 mm clearance) instead of 90°; used to test the get-up keyframes. |
| `mjcf/johnny_e1_print45/60/75.xml` | e1 with lighter printed parts (45 / 60 / 75 % infill mass), for mass-sensitivity tests. |
| `mjcf/acdc4robot-export-report.json` | The CAD exporter's report (joints, links, units). |
| `mjcf/meshes/` | 71 STL meshes: printed brackets, servos, feet, torso, battery, Pi, BMS, IMU, power boards. |
| `joint-mappings.txt` | CAD joint name (Revolute-N) → robot joint name. |
| `images/` | Design renders and the skills montage used in the READMEs. |
| `tools/render_views.py` | Redraws the renders in `images/` from the MJCF. |

## The 18 joints

| Side | Arm | Leg |
|---|---|---|
| left / right | `arm-roll`, `arm-pitch`, `arm-elbow` | `hip-yaw`, `hip-roll`, `hip-pitch`, `knee`, `ankle-pitch`, `ankle-roll` |

**Naming gotcha:** in this MJCF `<side>-hip-yaw` rotates about the *forward* axis (it is really hip roll / abduction)
and `<side>-hip-roll` rotates about the *vertical* axis (really hip yaw). Wire servos by axis, not by name.
The rest pose of the MJCF is a T-pose (arms out); the skills hang the arms with arm-pitch ±1.4 rad.

Model frame: the base frame sits at the CAD origin (not the centre of mass); Johnny's forward axis is −y.

## How the model is made
1. The CAD (Fusion 360) is exported with the ACDC4Robot plugin → `johnny_with_electronics.xml` + meshes.
2. `johnny-rl/mjcf_scripts/build_sim_model.py` turns that export into the sim-ready `johnny_e1.xml`.
   The export files are never edited by hand.
3. Servo dynamics that are not in the file (joint damping 0.64, armature 0.01, friction 0.05, torque–speed curve
   3 N·m stall / 4.7 rad/s) are applied by the simulation code; they are estimates until measured on a real servo.

## Use it
```python
import mujoco
m = mujoco.MjModel.from_xml_path("johnny-design/mjcf/johnny_e1.xml")   # meshes load relative to the file
```
```bash
python -m mujoco.viewer --mjcf johnny-design/mjcf/johnny_e1.xml        # interactive viewer
python johnny-design/tools/render_views.py                              # redraw images/ (pip install mujoco numpy pillow)
```
