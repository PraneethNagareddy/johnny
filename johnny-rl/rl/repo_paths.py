"""Locations inside the johnny monorepo, so no script depends on where the repo is checked out.

  E1_XML      johnny-design/mjcf/johnny_e1.xml (the current robot model)
  CAD_XML     johnny-design/mjcf/johnny_with_electronics.xml (raw CAD export)
  KEYFRAMES   johnny-rl/stance/keyframes
  D2_XML      the OLD robot model (descriptor2), NOT in the repo: $JOHNNY_D2_XML or its old place on the owner's Mac.
              Only the old-model runs (walk_v7b, omni_v4, run_v2, squat_v1, oneleg_v4, getup2_v1) need it.

resolve_xml(path) maps model paths saved in older run configs (absolute paths from before the monorepo)
to their place in the repo, so `runs/<name>/config.json` keeps working unchanged.
"""
import os
from pathlib import Path

RL_DIR = Path(__file__).resolve().parent
RL_ROOT = RL_DIR.parent                         # johnny-rl/
REPO = RL_ROOT.parent                           # the johnny monorepo
DESIGN = REPO / "johnny-design" / "mjcf"
E1_XML = str(DESIGN / "johnny_e1.xml")
CAD_XML = str(DESIGN / "johnny_with_electronics.xml")
KEYFRAMES = RL_ROOT / "stance" / "keyframes"
D2_XML = os.environ.get("JOHNNY_D2_XML",
                        os.path.expanduser("~/CLionProjects/johnny-sim/descriptor2-com-adjusted/descriptor2.xml"))

_OLD_DESIGN_DIR = "with-electronics/johnny_with_electronics/"
_OLD_RL_DIR = "PycharmProjects/johnny-rl/"


def resolve_xml(path):
    """Old absolute paths -> the repo; anything else (or None) unchanged."""
    if not path:
        return path
    p = str(path)
    if _OLD_DESIGN_DIR in p:                    # always use the repo copy of the design files
        return str(DESIGN / p.split(_OLD_DESIGN_DIR, 1)[1])
    if os.path.exists(p):
        return p
    if "descriptor2" in p and os.path.exists(D2_XML):
        return D2_XML
    return p


def resolve_file(path):
    """Old absolute paths into johnny-rl (keyframes etc.) -> the repo copy."""
    p = str(path)
    if not os.path.exists(p) and _OLD_RL_DIR in p:
        return str(RL_ROOT / p.split(_OLD_RL_DIR, 1)[1])
    return p
