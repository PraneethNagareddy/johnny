"""Render the README screenshots of Johnny's design from the MJCF (johnny_e1.xml), standing with the arms down.

Colours are applied in memory only (the MJCF files are never modified):
  servos (*joint*) charcoal, printed brackets and torso off-white, feet orange, electronics by part.

  python tools/render_views.py            # from johnny-design/, writes images/*.png
Needs: pip install mujoco numpy pillow
"""
import os
import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "..", "mjcf", "johnny_e1.xml")
OUT = os.path.join(HERE, "..", "images")
W, H = 1200, 1500
POSE = {"left-arm-pitch": 1.4, "right-arm-pitch": -1.4}   # arms hanging at the sides (MJCF rest pose is a T-pose)

COLORS = [  # (substring of the mesh/body name, rgba), first match wins
    ("Raspberry", (0.10, 0.45, 0.20, 1)), ("Battery_21700", (0.15, 0.35, 0.75, 1)), ("Battery_Holder", (0.2, 0.2, 0.22, 1)),
    ("BMS", (0.25, 0.25, 0.28, 1)), ("Daly", (0.12, 0.12, 0.14, 1)), ("IMU", (0.55, 0.1, 0.6, 1)),
    ("fe_urt", (0.1, 0.3, 0.6, 1)), ("perfboard", (0.75, 0.6, 0.3, 1)), ("xt60", (0.85, 0.75, 0.1, 1)),
    ("XT60", (0.85, 0.75, 0.1, 1)), ("mg2d", (0.3, 0.3, 0.3, 1)), ("servo_hub", (0.3, 0.32, 0.35, 1)),
    ("foot", (0.95, 0.45, 0.10, 1)), ("joint", (0.16, 0.16, 0.18, 1)), ("eblow", (0.16, 0.16, 0.18, 1)),
    ("base_link", (0.88, 0.89, 0.91, 1)), ("", (0.93, 0.93, 0.90, 1)),
]


def build():
    spec = mujoco.MjSpec.from_file(XML)
    spec.meshdir = os.path.join(os.path.dirname(XML), spec.meshdir or "")
    tex = spec.add_texture(); tex.name = "grid"; tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER; tex.rgb1 = [0.82, 0.84, 0.87]; tex.rgb2 = [0.74, 0.76, 0.80]
    tex.width = tex.height = 512
    mat = spec.add_material(); mat.name = "grid"
    texs = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE); texs[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "grid"
    mat.textures = texs; mat.texrepeat = [30, 30]; mat.reflectance = 0.0
    sky = spec.add_texture(); sky.name = "sky"; sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT; sky.rgb1 = [0.97, 0.98, 1.0]; sky.rgb2 = [0.80, 0.85, 0.92]
    sky.width = sky.height = 512
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.material = "grid"; continue
        key = g.meshname or ""
        g.rgba = next(c for s, c in COLORS if s in key)
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]; spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.visual.quality.shadowsize = 4096
    spec.visual.global_.offwidth = W; spec.visual.global_.offheight = H
    l = spec.worldbody.add_light(); l.pos = [0.6, -0.8, 1.2]; l.dir = [-0.5, 0.7, -0.9]; l.castshadow = True
    l.diffuse = [0.5, 0.5, 0.5]
    m = spec.compile(); d = mujoco.MjData(m)
    for n, v in POSE.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = v
    mujoco.mj_kinematics(m, d)
    # put the soles on the floor: lowest mesh vertex over all robot geoms
    zmin = np.inf
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
            mi = m.geom_dataid[gi]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
            zmin = min(zmin, (v @ d.geom_xmat[gi].reshape(3, 3).T + d.geom_xpos[gi])[:, 2].min())
    d.qpos[2] -= zmin; mujoco.mj_forward(m, d)
    return m, d


def main():
    os.makedirs(OUT, exist_ok=True)
    m, d = build()
    com = d.subtree_com[0].copy(); com[2] = 0.17
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera(); cam.lookat[:] = com; cam.distance = 0.75
    # forward axis is -y in this model: azimuth -90 looks at the front
    views = {"front": (-90, -8), "three_quarter": (-50, -14), "side": (0, -6), "back": (90, -8), "top_down": (-60, -55)}
    shots = {}
    for name, (az, el) in views.items():
        cam.azimuth, cam.elevation = az, el
        r.update_scene(d, cam); img = r.render(); shots[name] = img
        Image.fromarray(img).save(os.path.join(OUT, f"johnny_{name}.png"))
    # overview strip: front | three-quarter | side | back
    strip = np.concatenate([shots[k][150:-150, 200:-200] for k in ("front", "three_quarter", "side", "back")], axis=1)
    im = Image.fromarray(strip); im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
    im.save(os.path.join(OUT, "johnny_overview.png"))
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
