import mujoco
import numpy as np
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'rl'))
from repo_paths import D2_XML

# Load model
model_path = D2_XML
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# Important: Must run mj_forward to populate xipos (and thus COM)
mujoco.mj_forward(model, data)

# Compute COM manually
def compute_com(model, data):
    xipos = data.xipos.copy()       # shape (nbody, 3)
    body_mass = model.body_mass     # shape (nbody,)
    total_mass = body_mass.sum()
    return (xipos.T * body_mass).sum(axis=1) / total_mass

com = compute_com(model, data)
print("COM (x, y, z) [m]:", com.round(4))
print(f"COM height above ground: {com[2]:.3f} m")

# Check upright: what's the z-direction of torso (body index 1 usually)?
# First find root & torso body IDs
root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "root")  # usually 1
torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")  # maybe 2 or higher

if torso_id != -1:
    # Get body z-axis in world frame
    q = data.qpos[7 * (torso_id + 1): 7 * (torso_id + 1) + 4]  # ❌ WRONG for tree structure!
    # ✅ CORRECT: use body orientation from data.xquat
    q = data.xquat[torso_id]  # root=1 → index 1
    up = np.array([0., 0., 1.])
    z_axis = np.zeros(3)
    mujoco.mju_quat2Vel(z_axis, q, up)
    print("Torso z-direction in world frame:", z_axis.round(4))
    print(f"Uprightness (dot with [0,0,1]): {np.dot(z_axis, up):.3f}")

# Also list bodies to verify names & IDs
print("\nBody breakdown:")
for i in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if name:
        xipos_i = data.xipos[i]
        print(f"  {i:2d}: {name:15s} | COM pos: ({xipos_i[0]:.3f}, {xipos_i[1]:.3f}, {xipos_i[2]:.3f})")
