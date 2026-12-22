"""Reference adapter: LLM tool calls (johnny_llm_tools.json) -> johnny-core planner WebSocket :8766 messages
(ARCHITECTURE.md §10b). The LLM runtime itself (local model on the Mac Studio) is not included: call
`bridge.call(tool_name, args)` from whatever tool-calling loop you use, and feed `bridge.events()` (goal_status, alert, state)
back to the model as observations.

    pip install websockets
    python planner_bridge.py --host praneethpi4.local --demo     # stand, walk 2 s forward, turn left 90 deg, sit

Keeps the 2 s planner heartbeat alive (a ping every 0.5 s); if this process dies, johnny-core cancels the active planner
goal, stops and stands.
"""
import argparse, asyncio, itertools, json, os, time

try:
    import websockets
except ImportError:  # pragma: no cover
    websockets = None

_ids = itertools.count(1)


def tool_to_message(name, args):
    """Pure mapping (unit-testable without a robot)."""
    args = dict(args)
    common = {k: args.pop(k) for k in ("after", "timeout_s") if k in args}
    gid = f"g-{next(_ids):04d}"
    if name == "johnny_cancel":
        return {"type": "goal_clear"} if args.get("id") == "*" else {"type": "goal_cancel", "id": args["id"]}
    if name == "johnny_status":
        return {"type": "state_get"}
    if name == "johnny_queue":
        return {"type": "goal_list"}
    if name == "johnny_skill":
        goal = {"type": "skill", "params": args}
    elif name == "johnny_velocity":
        goal = {"type": "velocity", "params": args}
        common.setdefault("timeout_s", float(args["duration_s"]) + 5.0)
    elif name == "johnny_move_relative":
        goal = {"type": "move_relative", "params": args}
        common.setdefault("timeout_s", 30.0)
    elif name == "johnny_wait":
        goal = {"type": "wait", "params": args}
    elif name == "johnny_gesture":
        goal = {"type": "gesture", "params": args}
    else:
        raise ValueError(f"unknown tool {name}")
    goal.update(id=gid, preempt="queue", **common)
    return {"type": "goal_submit", "goal": goal}


class PlannerBridge:
    def __init__(self, url, token=None):
        self.url, self.ws, self._events = url, None, asyncio.Queue()
        self.token = token if token is not None else os.environ.get("JOHNNY_PLANNER_TOKEN")

    async def connect(self):
        self.ws = await websockets.connect(self.url)
        hello = {"type": "hello", "role": "planner"}
        if self.token:
            hello["token"] = self.token                     # johnny-core --planner-token / JOHNNY_PLANNER_TOKEN
        await self.ws.send(json.dumps(hello))
        asyncio.create_task(self._reader()); asyncio.create_task(self._heartbeat())

    async def _reader(self):
        async for raw in self.ws:
            await self._events.put(json.loads(raw))

    async def _heartbeat(self):
        while True:
            await self.ws.send(json.dumps({"type": "ping", "t": time.time()})); await asyncio.sleep(0.5)

    async def call(self, name, args):
        msg = tool_to_message(name, args)
        await self.ws.send(json.dumps(msg))
        return msg.get("goal", {}).get("id")

    async def wait_done(self, gid, timeout=60):
        """Return the final goal_status for gid (succeeded / failed / rejected / cancelled / preempted)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            ev = await asyncio.wait_for(self._events.get(), timeout)
            if ev.get("type") == "goal_status" and ev.get("id", "").endswith(gid) and \
                    ev.get("status") in ("succeeded", "failed", "rejected", "cancelled", "preempted"):
                return ev
        return {"status": "timeout"}


async def demo(host, port, token=None):
    b = PlannerBridge(f"ws://{host}:{port}", token); await b.connect()
    plan = [("johnny_skill", {"skill": "stand"}), ("johnny_velocity", {"vx": 0.15, "vy": 0, "yaw": 0, "duration_s": 2}),
            ("johnny_move_relative", {"dx": 0, "dy": 0, "dyaw": 1.5708}), ("johnny_skill", {"skill": "sit"})]
    for name, args in plan:
        gid = await b.call(name, args); res = await b.wait_done(gid)
        print(name, args, "->", res)
        if res.get("status") != "succeeded":
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="praneethpi4.local"); ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--token", default=None, help="planner token (default: $JOHNNY_PLANNER_TOKEN)")
    ap.add_argument("--demo", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or not a.demo:
        tools = json.load(open(__file__.replace("planner_bridge.py", "johnny_llm_tools.json")))["tools"]
        samples = {"johnny_skill": {"skill": "squat", "depth": 0.6}, "johnny_velocity": {"vx": 0.1, "vy": 0, "yaw": 0.3, "duration_s": 2},
                   "johnny_move_relative": {"dx": 0.5, "dy": 0, "dyaw": 0}, "johnny_wait": {"duration_s": 1},
                   "johnny_gesture": {"name": "wave"}, "johnny_cancel": {"id": "*"}, "johnny_status": {}, "johnny_queue": {}}
        for t in tools:
            print(t["name"], "->", json.dumps(tool_to_message(t["name"], samples[t["name"]])))
    else:
        asyncio.run(demo(a.host, a.port, a.token))
