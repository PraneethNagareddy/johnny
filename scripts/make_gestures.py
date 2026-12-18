"""Build the starter gesture library and keep only gestures that pass the MuJoCo physics check.
Signs (from the MJCF + RL notes): arm pitch L+ / R- = arm down, R+ / L- = arm up; crouch = hip pitch -, knee +, ankle pitch -.
usage: .venv/bin/python scripts/make_gestures.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
import physics

DOWN = {"left-arm-pitch": 1.4, "right-arm-pitch": -1.4, "left-arm-elbow": 0.0, "right-arm-elbow": 0.0,
        "left-arm-roll": 0.0, "right-arm-roll": 0.0}
LEGS0 = {f"{s}-{j}": 0.0 for s in ("left", "right") for j in ("hip-pitch", "knee", "ankle-pitch")}


def seq(*steps):
    t, out = 0.0, []
    for dt, q in steps:
        t += dt; out.append({"t": round(t, 3), "q": q})
    return out


def g(name, note, *steps, loops=1):
    return {"format": "johnny-gesture", "version": 1, "name": name, "lead_in": 1.0, "loops": loops, "interp": "min-jerk",
            "units": "rad", "keyframes": seq(*steps), "_note": note}


def crouch(d):  # hip -d, knee +2d, ankle -d keeps the shin/torso geometry roughly balanced
    return {"left-hip-pitch": -d, "right-hip-pitch": -d, "left-knee": 2 * d, "right-knee": 2 * d,
            "left-ankle-pitch": -d, "right-ankle-pitch": -d}


up_r = {**DOWN, "right-arm-pitch": 1.3}
up_both = {**DOWN, "right-arm-pitch": 1.3, "left-arm-pitch": -1.3}
lib = [
    g("arms_down", "rest pose: T-pose arms lowered to the sides", (1.5, {**DOWN, **LEGS0})),
    g("wave", "raise right arm, wave the elbow 3x, lower", (1.0, DOWN), (1.4, up_r),
      *[(0.35, {**up_r, "right-arm-elbow": e}) for e in (0.5, -0.3, 0.5, -0.3, 0.5, -0.3)], (1.4, DOWN)),
    g("wave_both", "both arms up, wave both elbows (mirrored)", (1.0, DOWN), (1.2, up_both),
      *[(0.4, {**up_both, "right-arm-elbow": e, "left-arm-elbow": -e}) for e in (0.5, -0.3, 0.5, -0.3)], (1.2, DOWN)),
    g("cheer", "arms up with a small knee dip", (1.0, DOWN), (1.4, {**up_both, **crouch(0.25)}), (0.6, {**up_both, **LEGS0}),
      (0.6, {**up_both, **crouch(0.25)}), (0.6, {**up_both, **LEGS0}), (1.4, DOWN)),
    g("nod_bow", "small bow from the hips, arms down", (1.0, {**DOWN, **LEGS0}),
      (1.2, {**DOWN, "left-hip-pitch": -0.35, "right-hip-pitch": -0.35, "left-ankle-pitch": 0.1, "right-ankle-pitch": 0.1}),
      (0.6, {**DOWN, "left-hip-pitch": -0.35, "right-hip-pitch": -0.35, "left-ankle-pitch": 0.1, "right-ankle-pitch": 0.1}),
      (1.2, {**DOWN, **LEGS0})),
    g("squat", "slow squat and stand, arms forward for balance",
      (1.0, {**DOWN, **LEGS0}), (1.5, {**DOWN, "left-arm-pitch": 0.0, "right-arm-pitch": 0.0, **crouch(0.55)}),
      (0.8, {**DOWN, "left-arm-pitch": 0.0, "right-arm-pitch": 0.0, **crouch(0.55)}), (1.5, {**DOWN, **LEGS0})),
]

print(f"{'gesture':12s} {'ok':3s} {'dur':>5s} {'tilt°':>6s} {'slip mm':>7s}  too_fast / saturated")
for gest in lib:
    r = physics.simulate(gest, {})
    ok = not r["fell"] and not r["too_fast"]
    print(f"{gest['name']:12s} {'✓' if ok else '✗':3s} {r['duration']:5.1f} {r['max_tilt']:6.1f} {r['slip']*1000:7.1f}  "
          f"{r['too_fast']} {r['saturated']}" + (f"  FELL at {r['fell_at']:.2f}s" if r["fell"] else ""))
    gest["physics_check"] = dict(passed=ok, max_tilt_deg=r["max_tilt"], foot_slip_m=r["slip"], fell=r["fell"])
    if ok:
        (ROOT / "gestures" / f"{gest['name']}.gesture.json").write_text(json.dumps(gest, indent=1))
