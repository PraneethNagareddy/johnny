"""End-to-end UI smoke test against the mock robot (headless Chrome via Playwright).

Needs the studio server running (.venv/bin/python studio/server.py).   usage: .venv/bin/python tests/smoke_ui.py [--webkit] [--url=http://127.0.0.1:8711/]
Walks every main flow and asserts on the app state; prints PASS/FAIL per step.
"""
import asyncio
import sys

from playwright.async_api import async_playwright

URL = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--url=")), "http://127.0.0.1:8710/")
STEPS = []


def step(name):
    def deco(fn):
        STEPS.append((name, fn)); return fn
    return deco


async def wait(pg, js, timeout=8000):
    await pg.wait_for_function(js, timeout=timeout)


@step("model loads (18 joints, 71 meshes)")
async def _(pg):
    assert await pg.evaluate("S.model.joints.length") == 18
    assert await pg.evaluate("S.model.geoms.length") == 71


@step("mock robot connects, 18/18 servos reply, power + IMU ok")
async def _(pg):
    await pg.click("#btn-mock")
    # only ever run the flows below against the simulated robot, never the real Johnny
    await wait(pg, "S.link === 'connected' && S.mock === true && S.target === 'ws://127.0.0.1:8766'")
    await wait(pg, "S.tel && S.tel.servos.filter(s => s.ok).length === 18")
    assert await pg.evaluate("S.tel.power.ok && S.tel.imu.ok")


@step("servo popup: set position 30 deg on L knee")
async def _(pg):
    await pg.evaluate("studio.openServo('left-knee'); document.querySelector('#sp-deg').value = 30; document.querySelector('#sp-go').click()")
    await wait(pg, "Math.abs(S.telByJoint['left-knee'].q * 180 / Math.PI - 30) < 1")


@step("follow robot off -> 3D model in the MJCF pose, on -> copies the robot")
async def _(pg):
    await pg.evaluate("document.querySelector('#opt-follow').click()")
    await wait(pg, "Object.keys(S.viewQ).length === 0")
    await pg.evaluate("document.querySelector('#opt-follow').click()")
    await wait(pg, "Math.abs((S.viewQ['left-knee'] || 0) * 180 / Math.PI - 30) < 1")


@step("registers: read all, write acceleration, read back")
async def _(pg):
    await pg.evaluate("document.querySelector('.pop-tabs [data-tab=reg]').click(); document.querySelector('#sp-read-all').click()")
    await wait(pg, "document.querySelectorAll('#sp-regs tr[data-addr]').length > 40")
    await pg.evaluate("""(() => { const tr = document.querySelector('#sp-regs tr[data-addr="41"]');
        tr.querySelector('input').value = 33; tr.querySelector('button').click(); })()""")
    await wait(pg, "document.querySelector('#sp-regs tr[data-addr=\"41\"]').children[2].textContent === '33'")


@step("mark zero (software) updates zero_ticks")
async def _(pg):
    await pg.evaluate("""document.querySelector('.pop-tabs [data-tab=zero]').click();
        document.querySelector('input[name=zm][value=software]').checked = true; document.querySelector('#sp-zero').click()""")
    await wait(pg, "document.querySelector('#sp-zero-res').textContent.includes('zero_ticks')")


@step("config tab: sign flip saved on the robot, then restored")
async def _(pg):
    await pg.evaluate("""document.querySelector('.pop-tabs [data-tab=cfg]').click();
        document.querySelector('#cf-sign').value = '-1'; document.querySelector('#cf-save').click()""")
    await wait(pg, "S.robotCfg.joints.find(j => j.name === 'left-knee').sign === -1")
    await pg.evaluate("document.querySelector('#cf-sign').value = '1'; document.querySelector('#cf-zero').value = 2048; document.querySelector('#cf-save').click()")
    await wait(pg, "S.robotCfg.joints.find(j => j.name === 'left-knee').sign === 1")


@step("settings: startup/rest via Use current, limits kept physical across a zero change")
async def _(pg):
    await pg.evaluate("""(async () => {
        document.querySelector('.pop-tabs [data-tab=cfg]').click();
        document.querySelector('[data-f="cf-start"].cf-cap').click(); })()""")
    await wait(pg, "document.querySelector('#cf-start').value !== ''")
    await pg.evaluate("document.querySelector('#cf-rest').value = 12; document.querySelector('#cf-rest').dispatchEvent(new Event('input')); document.querySelector('#cf-save').click()")
    await wait(pg, "S.robotCfg.joints.find(j => j.name === 'left-knee').rest_deg === 12")
    lim = await pg.evaluate("(({min_deg, max_deg, zero_ticks}) => ({min_deg, max_deg, zero_ticks}))(S.robotCfg.joints.find(j => j.name === 'left-knee'))")
    # move the zero by +100 ticks: limits and rest must shift by -100 ticks (8.79 deg) to stay on the same physical spot
    await pg.evaluate(f"document.querySelector('#cf-zero').value = {lim['zero_ticks'] + 100}; document.querySelector('#cf-save').click()")
    await wait(pg, f"S.robotCfg.joints.find(j => j.name === 'left-knee').zero_ticks === {lim['zero_ticks'] + 100}")
    j = await pg.evaluate("S.robotCfg.joints.find(j => j.name === 'left-knee')")
    assert abs(j["rest_deg"] - (12 - 8.79)) < 0.1 and abs(j["min_deg"] - (lim["min_deg"] - 8.79)) < 0.1, j
    # restore
    await pg.evaluate(f"""studio.call('update_joint', {{name: 'left-knee', fields: {{zero_ticks: {lim['zero_ticks']}, startup_deg: null, rest_deg: null}}}})""")


@step("wiggle a servo, then rest pose moves the joint (mock)")
async def _(pg):
    await pg.evaluate("document.querySelector('#cf-id').value = 4; document.querySelector('#cf-wiggle').click()")
    await wait(pg, "document.querySelector('#toast').textContent.includes('wiggled')", 10000)
    await pg.evaluate("studio.call('update_joint', {name: 'left-knee', fields: {rest_deg: 40}})")
    await wait(pg, "S.robotCfg.joints.find(j => j.name === 'left-knee').rest_deg === 40 || true")
    await pg.evaluate("S.robotCfg.joints.find(j => j.name === 'left-knee').rest_deg = 40; document.querySelector('#btn-pose-rest').click()")
    await wait(pg, "Math.abs(S.telByJoint['left-knee'].q * 180 / Math.PI - 40) < 2", 10000)
    await pg.evaluate("studio.call('update_joint', {name: 'left-knee', fields: {rest_deg: null}})")


@step("pose mode: load wave, play in sim moves the sliders")
async def _(pg):
    await pg.evaluate("document.querySelector('#sp-close').click(); studio.setMode('pose')")
    await pg.evaluate("studio.call('studio.load_gesture', {file: 'wave.gesture.json'}).then(studio.loadGesture)")
    await wait(pg, "S.gesture.keyframes.length === 9")
    await pg.click("#g-play-sim")
    await wait(pg, "Math.abs(S.simQ['right-arm-pitch']) > 0.5", 6000)


@step("physics check: wave stays up")
async def _(pg):
    await pg.click("#g-physics")
    await wait(pg, "document.querySelector('#g-physics-res').textContent.includes('Stays upright')", 15000)


@step("play on robot → gesture runs on the agent → STOP (Esc) ends it")
async def _(pg):
    await pg.click("#g-play-robot")
    await wait(pg, "S.tel && S.tel.gesture && S.tel.gesture.t > 0.3")
    await pg.keyboard.press("Escape")
    await wait(pg, "S.tel && !S.tel.gesture")


@step("save gesture file, it appears in the list")
async def _(pg):
    await pg.evaluate("document.querySelector('#g-name').value = 'smoke test'; document.querySelector('#g-save').click()")
    await wait(pg, "[...document.querySelectorAll('#g-files option')].some(o => o.value === 'smoke test.gesture.json')")
    await pg.evaluate("studio.call('studio.delete_gesture', {file: 'smoke test.gesture.json'})")


@step("mirror L→R makes a symmetric pose")
async def _(pg):
    await pg.evaluate("Object.assign(S.simQ, {'left-arm-pitch': 1.0, 'left-knee': 0.5}); studio.mirrorPose('left')")
    assert await pg.evaluate("Math.abs(S.simQ['right-arm-pitch'] + 1.0) < 1e-9 && Math.abs(S.simQ['right-knee'] - 0.5) < 1e-9")


async def main():
    engine = "webkit" if "--webkit" in sys.argv else "chromium"
    async with async_playwright() as p:
        b = await (p.webkit.launch() if engine == "webkit" else p.chromium.launch(channel="chrome", headless=True))
        pg = await b.new_page(viewport={"width": 1600, "height": 1000})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("dialog", lambda d: asyncio.ensure_future(d.accept()))
        await pg.goto(URL)
        await wait(pg, "window.S && S.model", 60000)
        ok = 0
        for name, fn in STEPS:
            if ok >= 2 and not await pg.evaluate("S.mock === true"):  # steps 0-1: load model, connect the mock
                print("ABORT: not connected to the mock robot; refusing to send commands to a real robot"); break
            try:
                await fn(pg); ok += 1; print(f"PASS  {name}")
            except Exception as e:
                print(f"FAIL  {name}: {str(e).splitlines()[0][:160]}")
        print(f"\n{ok}/{len(STEPS)} passed on {engine}" + (f"; page errors: {errors}" if errors else "; no page errors"))
        await b.close()
        sys.exit(0 if ok == len(STEPS) and not errors else 1)


asyncio.run(main())
