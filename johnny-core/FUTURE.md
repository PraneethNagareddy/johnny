# johnny-core: future features (not scheduled)

Ideas that are agreed in principle but sit after the milestones in [PLAN.md](PLAN.md). Each has a sketch of
how it fits [ARCHITECTURE.md](ARCHITECTURE.md).

## LLM planner (full implementation)
The schema and the GoalManager are in M4 (ARCHITECTURE §10b). Still to do:
- the LLM agent loop on the Mac Studio, with a tool spec generated from the Goal schema
- memory of places ("kitchen", "dock")
- `say` / `led` goals
- an autonomous idle-behaviour source (lowest authority)

## Navigation: Nav2 and odometry
- `/odom` and tf odom→base_link from StateEstimator v2.
- Nav2 drives `/cmd_vel`, which becomes a velocity goal (already planned).
- Later a lidar or depth camera on the Pi or Mac, and maps.
- `move_relative` becomes closed loop on odometry rather than timed.

## StateEstimator v2
- Base velocity: a KF that fuses leg kinematics (stance foot) with the IMU.
- Odometry: x, y, yaw.
- COM from FK + link masses, and the support polygon / stability margin.
- Foot contact with a learned or tuned load model.
- Must stay < 0.3 ms per tick with no allocation, or move to its own stage with `every_n_ticks`.

## sysid → sim retrain loop
- The `sysid` tool logs steps and a chirp on one servo at 200+ Hz (goal, position, speed, load, regs 21–23).
- johnny-rl fits the actuator model (delay, kp/kd, friction, backlash), retrains, and exports `johnny-policy/1`.
- The golden test in johnny-core gates each new export.
- Repeat every time the servos, firmware or mass change.

## Docking and charging
- The Dock skill (keyframes + alignment), using `isCharging()` to confirm.
- A planner goal `dock` when `isLowBattery()`.
- Needs a dock design and a way to sense it (marker or IR).

## `--sim` SIL mode with MuJoCo
- A `SimSerialPort` / `SimImu` / `SimPower` backed by a stepped MuJoCo model on the Mac, behind the same
  interfaces as the mocks, so the full johnny-core (skills, safety, planner) runs against physics.
- Lets M3/M4 be tested end to end before the robot is involved, and adds CI for the planner.

## LEDs and sound
- New resources (Head, LEDs, Speaker) in the ResourceSet, so gestures can run in parallel with locomotion.
- Alerts map to LED patterns (low battery, fault).

## Gesture authoring with Studio
- Studio records keyframes and checks them in MuJoCo on the Mac.
- johnny-core's self-collision check provides a dry-run `check_pose` / `check_gesture` command that returns the
  colliding pairs, so Studio can show them.
- Gestures stored in a shared format; KeyframeSkill plays them with min-jerk interpolation.

## Other
- IMU FIFO reads at 1 kHz with time stamps; servo temperature and overload guards (stages already listed as planned).
- A hardware e-stop on GPIO.
- A smaller collision bundle (binary STL or decimated), which needs new goldens.
- Telemetry over UDP or ROS bags for long logs.
