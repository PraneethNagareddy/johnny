"""Protocol + agent tests without hardware:  .venv/bin/python tests/test_agent.py"""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import sts

# packet bytes checked against the Feetech manual examples
assert sts.packet(1, sts.PING) == bytes.fromhex("ffff010201fb"), sts.packet(1, sts.PING).hex()
# read present position (addr 56, 2 bytes) from id 1:  FF FF 01 04 02 38 02 BE
assert sts.packet(1, sts.READ, bytes([56, 2])) == bytes.fromhex("ffff0104023802be")
# sign-magnitude
assert sts.decode(0x8005, 2, 15) == -5 and sts.encode(-5, 2, 15) == bytes([5, 0x80])
assert sts.decode(0x0805, 2, 11) == -5 and sts.encode(-5, 2, 11) == bytes([5, 0x08])
assert sts.rad_to_ticks(math.pi / 2, 2048, 1) == 3072 and sts.rad_to_ticks(math.pi / 2, 2048, -1) == 1024
assert abs(sts.ticks_to_rad(3072, 2048, 1) - math.pi / 2) < 1e-9

# mock bus end to end through the real protocol code
bus = sts.StsBus(sts.MockSerial([1, 2, 3]))
assert bus.ping(2) and not bus.ping(9)
bus.write_reg(1, 42, 3000); bus.write(1, 40, b"\x01")
assert bus.read_reg(1, 42) == 3000
r = bus.sync_read([1, 2, 7, 3], 56, 15)          # 7 is missing: 1, 2 and 3 must still come back
assert r[1] and r[2] and r[3] and r[7] is None, r
bus.write_reg(2, 31, -12); assert bus.read_reg(2, 31) == -12      # EEPROM unlock/lock path
bus.sync_write(42, {1: sts.encode(1000, 2, 15), 2: sts.encode(1100, 2, 15)})
assert bus.read_reg(2, 42) == 1100
bus.write(3, 40, bytes([128])); assert bus.read_reg(3, 56) == 2048  # calibration
# a late reply from an earlier command (another servo, empty params) must not be taken as this answer
stale = lambda sid: (lambda body: b"\xff\xff" + body + bytes([sts.checksum(body)]))(bytes([sid, 2, 0]))
bus.ser.late = stale(2); assert bus.read_reg(1, 42) == 1000          # read from 1 skips 2's stray status
bus.ser.late = stale(3); r = bus.sync_read([1, 2], 56, 15)           # sync read ignores a short stray packet
assert r[1] and len(r[1]) == 15 and r[2] and len(r[2]) == 15, r
print("all agent tests passed")

# targets outside the servo's travel are clamped to 0..4095 (never a negative / multi-turn goal)
import json, tempfile
sys.argv = ["x"]
import johnny_agent
cfg = json.loads((Path(__file__).resolve().parents[1] / "agent" / "robot_config.json").read_text())
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
    json.dump(cfg, f)
robot = johnny_agent.Robot(Path(f.name), mock=True)
ank = robot.joints["left-ankle-pitch"]
assert robot.q_to_ticks(ank, math.radians(-240)) == 0 and 0 <= robot.q_to_ticks(ank, math.radians(80)) <= 4095
print("clamp test passed")

# Mark zero = the SQUARE pose: the servo's current position must read q = square_deg (knee -30), not q = 0;
# limits (MJCF angles) are not shifted by the servo's pre-calibration offset
for method in ("servo", "software"):
    kn = robot.joints["left-knee"]; sid = kn["id"]
    assert kn["square_deg"] == -30.0 and robot.joints["left-hip-pitch"]["square_deg"] == 5.0
    lim = (kn["min_deg"], kn["max_deg"])
    res = robot.set_zero(sid, method)
    present = robot.bus_of(sid).read_reg(sid, 56)
    q = math.degrees(sts.ticks_to_rad(present, kn["zero_ticks"], kn["sign"]))
    assert abs(q - (-30.0)) < 0.1, (method, q, res)
    assert (kn["min_deg"], kn["max_deg"]) == lim, (lim, kn)
print("square-pose zero test passed")

# a direction flip after Mark zero pivots about the square pose: the marked straight knee must still read -30,
# not +30 (the zero used to stay put, mirroring the square offset)
kn = robot.joints["right-knee"]; sid = kn["id"]
robot.set_zero(sid, "software")
present = robot.bus_of(sid).read_reg(sid, 56)
for sign in (-1, 1):
    robot.update_joint("right-knee", {"sign": sign})
    q = math.degrees(sts.ticks_to_rad(present, kn["zero_ticks"], kn["sign"]))
    assert kn["sign"] == sign and abs(q - (-30.0)) < 0.1, (sign, q, kn)
print("direction-flip zero test passed")

# gesture frames clear a speed/acc left in a servo's RAM by set_position (else that servo lags: wave_both right arm)
ap = robot.joints["right-arm-pitch"]; sid = ap["id"]; b = robot.bus_of(sid)
robot.set_position(sid, deg=10, speed=600, acc=20)
assert b.read_reg(sid, 46) == 600 and b.read(sid, 41, 1)[0] == 20
robot.write_targets({"right-arm-pitch": math.radians(30)})
assert b.read_reg(sid, 46) == 0 and b.read(sid, 41, 1)[0] == 0, (b.read_reg(sid, 46), b.read(sid, 41, 1))
assert abs(math.degrees(sts.ticks_to_rad(b.read_reg(sid, 42), ap["zero_ticks"], ap["sign"])) - 30) < 0.2
print("gesture speed-reset test passed")
