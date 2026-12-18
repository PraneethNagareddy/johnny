"""Headless screenshots of the running studio (uses installed Google Chrome via Playwright).

usage: python scripts/screenshot.py out.png [--mock] [--mode telemetry|pose] [--js "<js to run first>"] [--wait 3]
"""
import argparse
import asyncio

from playwright.async_api import async_playwright


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8710/")
    ap.add_argument("--js", action="append", default=[])
    ap.add_argument("--wait", type=float, default=3)
    ap.add_argument("--size", default="1680x1000")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu"])
        pg = await b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
        logs = []
        pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
        pg.on("pageerror", lambda e: logs.append(f"PAGEERROR: {e}"))
        pg.on("dialog", lambda d: asyncio.ensure_future(d.accept()))
        await pg.goto(a.url)
        await pg.wait_for_function("window.S && window.S.model", timeout=30000)
        await asyncio.sleep(1)
        for js in a.js:
            r = await pg.evaluate(js)
            if r is not None:
                print("js ->", r)
            await asyncio.sleep(0.6)
        await asyncio.sleep(a.wait)
        await pg.screenshot(path=a.out)
        for l in logs:
            print(l)
        await b.close()


asyncio.run(main())
