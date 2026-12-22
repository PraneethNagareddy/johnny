// Johnny Studio UI — three.js viewer + telemetry + servo menu + pose/gesture editor.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/CSS2DRenderer.js';

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const deg = r => r * 180 / Math.PI, rad = d => d * Math.PI / 180;
const fmt = (v, d = 1) => (v === undefined || v === null || Number.isNaN(v)) ? '–' : Number(v).toFixed(d);
const short = n => n.replace(/^left-/, 'L ').replace(/^right-/, 'R ').replace(/-/g, ' ');
const LIMBS = [['Left leg', /^left-(hip|knee|ankle)/], ['Right leg', /^right-(hip|knee|ankle)/],
               ['Left arm', /^left-arm/], ['Right arm', /^right-arm/]];

// ------------------------------------------------------------------ state
const S = {
  mode: 'telemetry', model: null, robotCfg: null, registers: null, statusBits: {},
  tel: null, telById: {}, telByJoint: {}, link: 'disconnected', target: '', mock: false,
  simQ: {}, selected: null, gesture: { name: 'wave', keyframes: [] }, activeKf: -1,
  powerHist: [], hist: {}, mirrorSent: {}, simPlay: null, metric: 'temp',
};
window.S = S; // handy in devtools

// ------------------------------------------------------------------ link to studio server
let ws, rid = 1; const pending = new Map();
function connectUI() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = ev => onMsg(JSON.parse(ev.data));
  ws.onclose = () => { setLink('disconnected', 'studio server gone'); setTimeout(connectUI, 1500); };
  ws.onopen = async () => {
    const st = await rpc('studio.status');
    $('#target').value = st.target || st.settings?.target || 'ws://johnny.local:8765';
    refreshGestureFiles(); refreshPorts();
  };
}
function rpc(cmd, args = {}) {
  return new Promise((res, rej) => {
    if (!ws || ws.readyState !== 1) return rej(new Error('studio not connected'));
    const id = rid++; pending.set(id, { res, rej });
    ws.send(JSON.stringify({ cmd, rid: id, ...args }));
    setTimeout(() => { if (pending.has(id)) { pending.delete(id); rej(new Error(`${cmd}: timeout`)); } }, cmd === 'studio.ble_wifi' ? 120000 : (cmd === 'scan' || cmd === 'studio.discover') ? 20000 : 6000);
  });
}
async function call(cmd, args, okMsg) {
  try { const r = await rpc(cmd, args); if (okMsg) toast(okMsg); return r; }
  catch (e) { toast(e.message, true); throw e; }
}
function onMsg(m) {
  if (m.type === 'reply') {
    const p = pending.get(m.rid); if (!p) return; pending.delete(m.rid);
    m.ok ? p.res(m.result) : p.rej(new Error(m.error));
  } else if (m.type === 'telemetry') onTelemetry(m);
  else if (m.type === 'hello') { S.robotCfg = m.config; S.registers = m.registers; S.statusBits = m.status_bits; S.mock = m.mock; buildTable(); setLink(S.link); }
  else if (m.type === 'link') setLink(m.state, m.detail, m.target);
  else if (m.type === 'event') onEvent(m);
  else if (m.type === 'ble_wifi' && m.address === S.wifiAddr && m.state === 'connecting') wifiMsg(`Johnny is joining ${m.ssid}…`);
}
function setLink(state, detail = '', target) {
  S.link = state; if (target !== undefined) S.target = target;
  const p = $('#link-pill');
  p.className = 'pill ' + (state === 'connected' ? (S.mock ? 'mock' : 'on') : state === 'disconnected' ? 'off' : 'wait');
  p.textContent = state === 'connected' ? (S.mock ? 'mock robot' : 'connected') : state;
  p.title = detail || S.target || '';
  if (state !== 'connected') { S.tel = null; }
  if (S.target && document.activeElement !== $('#target')) $('#target').value = S.target;
  $('#btn-connect').textContent = state === 'disconnected' ? 'Connect' : 'Disconnect';
}
let toastT;
function toast(msg, err = false, ms) {
  const t = $('#toast'); t.textContent = msg; t.className = 'show' + (err ? ' err' : '');
  clearTimeout(toastT); toastT = setTimeout(() => t.className = '', ms || (err ? 4500 : 2200));
}

// ------------------------------------------------------------------ 3D scene
const view = $('#viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.outputColorSpace = THREE.SRGBColorSpace;
view.appendChild(renderer.domElement);
const labelR = new CSS2DRenderer();
Object.assign(labelR.domElement.style, { position: 'absolute', top: 0, left: 0, pointerEvents: 'none' });
view.appendChild(labelR.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 20);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
function resetView() { camera.position.set(0.5, 0.36, 0.78); controls.target.set(0, 0.16, 0); controls.update(); }
resetView();
scene.add(new THREE.HemisphereLight(0xdde8ff, 0x20242a, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 2.2); sun.position.set(1, 2, 1.5); scene.add(sun);
const fill = new THREE.DirectionalLight(0x88aaff, 0.6); fill.position.set(-1.5, 0.8, -1); scene.add(fill);
const grid = new THREE.GridHelper(2, 40, 0x33404f, 0x1f2731); scene.add(grid);
const floor = new THREE.Mesh(new THREE.CircleGeometry(0.35, 48), new THREE.MeshBasicMaterial({ color: 0x141a22, transparent: true, opacity: 0.6 }));
floor.rotation.x = -Math.PI / 2; floor.position.y = -0.0005; scene.add(floor);

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h); labelR.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);

// --- quaternion helpers (MuJoCo order w,x,y,z) — same FK as studio/model_export.py (verified vs MuJoCo)
const qmul = (a, b) => [a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3], a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
                        a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1], a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]];
const qrot = (q, v) => qmul(qmul(q, [0, ...v]), [q[0], -q[1], -q[2], -q[3]]).slice(1);
const vadd = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]], vsub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
function fk(model, q, root) {
  const P = [], Q = [], A = {};
  model.bodies.forEach((b, i) => {
    let p, r;
    if (i === 0) { P[0] = [0, 0, 0]; Q[0] = [1, 0, 0, 0]; return; }
    if (i === 1) { p = root ? root.slice(0, 3) : model.rootPos; r = root ? root.slice(3, 7) : model.rootQuat; }
    else { p = vadd(P[b.parent], qrot(Q[b.parent], b.pos)); r = qmul(Q[b.parent], b.quat); }
    if (b.joint >= 0) {
      const j = model.joints[b.joint], a = q[j.name] || 0;
      const jq = [Math.cos(a / 2), ...j.axis.map(x => Math.sin(a / 2) * x)];
      const anchor = vadd(p, qrot(r, j.pos));
      r = qmul(r, jq); p = vsub(anchor, qrot(r, j.pos)); A[j.name] = anchor;
    }
    P[i] = p; Q[i] = r;
  });
  return { P, Q, A };
}

// --- robot instance (main or ghost)
class RobotView {
  constructor(model, blob, { ghost = false } = {}) {
    this.model = model; this.ghost = ghost;
    this.root = new THREE.Group(); this.root.rotation.x = -Math.PI / 2; // MuJoCo z-up -> three y-up
    this.tilt = new THREE.Group(); this.tilt.add(this.root);
    this.bodies = model.bodies.map(() => { const g = new THREE.Group(); this.root.add(g); return g; });
    this.meshes = [];
    const geoCache = RobotView.geoCache || (RobotView.geoCache = {});
    for (const g of model.geoms) {
      const mi = model.meshes[g.mesh];
      let geo = geoCache[g.mesh];
      if (!geo) {
        geo = new THREE.BufferGeometry();
        const v = new Float32Array(blob, mi.vOff, mi.vCount * 3), f = new Uint32Array(blob, mi.fOff, mi.fCount * 3);
        geo.setAttribute('position', new THREE.BufferAttribute(v, 3)); geo.setIndex(new THREE.BufferAttribute(f, 1));
        geo = geo.toNonIndexed(); geo.computeVertexNormals(); geoCache[g.mesh] = geo;
      }
      const c = new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2]);
      const mat = ghost ? new THREE.MeshBasicMaterial({ color: 0x4aa3ff, transparent: true, opacity: 0.16, depthWrite: false })
                        : new THREE.MeshStandardMaterial({ color: c, metalness: 0.25, roughness: 0.55, flatShading: true });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.fromArray(g.pos); mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      mesh.userData = { body: g.body, baseColor: c.clone(), name: g.name };
      this.bodies[g.body].add(mesh); this.meshes.push(mesh);
    }
    scene.add(this.tilt);
  }
  setPose(q, root) {
    const { P, Q, A } = fk(this.model, q, root);
    this.bodies.forEach((g, i) => { g.position.fromArray(P[i]); g.quaternion.set(Q[i][1], Q[i][2], Q[i][3], Q[i][0]); });
    this.anchors = A; return A;
  }
  centre() { // put the feet on the floor and the robot on the origin
    this.setPose({}); this.tilt.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(this.root);
    const c = box.getCenter(new THREE.Vector3());
    this.offset = new THREE.Vector3(-c.x, -box.min.y, -c.z);
    this.root.position.add(this.offset);
    this.height = box.max.y - box.min.y;
  }
}

// joint markers + labels (live on the main robot)
const markers = {}, labels = {};
function buildMarkers(robot) {
  for (const j of S.model.joints) {
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.0065, 16, 12), new THREE.MeshBasicMaterial({ color: 0x3fb950, depthTest: false, transparent: true, opacity: 0.9 }));
    m.renderOrder = 5; m.userData.joint = j.name; robot.root.add(m); markers[j.name] = m;
    const el = document.createElement('div'); el.className = 'jl'; el.innerHTML = short(j.name);
    el.addEventListener('pointerdown', e => { e.stopPropagation(); openServo(j.name); });
    const o = new CSS2DObject(el); robot.root.add(o); labels[j.name] = o;
  }
}
function placeMarkers(A) {
  for (const n in A) { markers[n]?.position.fromArray(A[n]); labels[n]?.position.fromArray(A[n]); }
}

// ------------------------------------------------------------------ picking
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let hoverJoint = null, downAt = null;
function jointOfBody(b) {
  const B = S.model.bodies;
  while (b > 0) { if (B[b].joint >= 0) return S.model.joints[B[b].joint].name; b = B[b].parent; }
  return null;
}
function pick(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObjects([...main.meshes, ...Object.values(markers)], false)[0];
  if (!hit) return null;
  return hit.object.userData.joint || jointOfBody(hit.object.userData.body);
}
function highlight(jn) {
  if (jn === hoverJoint) return; hoverJoint = jn;
  const bodiesOf = new Set();
  if (jn) S.model.bodies.forEach((b, i) => { if (jointOfBody(i) === jn) bodiesOf.add(i); });
  for (const m of main.meshes) m.material.emissive?.setHex(bodiesOf.has(m.userData.body) ? 0x16385c : 0x000000);
  renderer.domElement.style.cursor = jn ? 'pointer' : '';
}
renderer.domElement.addEventListener('pointermove', e => highlight(pick(e)));
renderer.domElement.addEventListener('pointerdown', e => downAt = [e.clientX, e.clientY]);
renderer.domElement.addEventListener('pointerup', e => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
  const jn = pick(e); if (jn) { S.mode === 'pose' ? selectSlider(jn) : openServo(jn); }
});

// ------------------------------------------------------------------ colours for metrics
const METRICS = {
  temp: { label: 'temperature', lo: 35, hi: 65, unit: '°C', get: s => s.temp },
  load: { label: 'load', lo: 0, hi: 80, unit: '%', get: s => Math.abs(s.load) },
  current: { label: 'current', lo: 0, hi: 1500, unit: 'mA', get: s => Math.abs(s.current_ma) },
  error: { label: 'tracking error', lo: 0, hi: 8, unit: '°', get: s => s.torque ? Math.abs(deg(s.q - s.q_goal)) : 0 },
};
function heat(x) { // 0..1 -> green..amber..red
  const c = new THREE.Color(); x = Math.max(0, Math.min(1, x));
  return x < 0.5 ? c.setRGB(0.25 + 1.3 * x * 0.5, 0.72, 0.31 - 0.1 * x) : c.setRGB(0.89 + 0.05 * (x - .5) * 2, 0.64 - 0.32 * (x - .5) * 2, 0.23 + 0.08 * (x - .5) * 2);
}
function updateLegend() {
  const m = METRICS[S.metric];
  $('#view-legend').innerHTML = `<span>${m.label}</span><span>${m.lo}${m.unit}</span><div class="bar"></div><span>${m.hi}${m.unit}</span>`;
}

// ------------------------------------------------------------------ telemetry
function onTelemetry(t) {
  S.tel = t; S.telById = {}; S.telByJoint = {};
  for (const s of t.servos) { S.telById[s.id] = s; S.telByJoint[s.joint] = s; }
  const now = performance.now() / 1000;
  for (const sv of t.servos) if (sv.ok) {
    const h = (S.hist[sv.joint] ||= []); h.push([now, deg(sv.q), sv.torque ? deg(sv.q_goal) : null, sv.current_ma]);
    while (h.length && h[0][0] < now - 20) h.shift();
  }
  if (S.demo) S.demo.samples.push([now, robotQ()]);
  if (t.power?.ok) { S.powerHist.push(t.power.power_w); if (S.powerHist.length > 300) S.powerHist.shift(); }
  if (S.gestureRobot && t.gesture) $('#g-progress div').style.width = (100 * t.gesture.t / t.gesture.duration) + '%';
  if (S.popJoint) updatePopLive();
}
function robotQ() { const q = {}; for (const s of S.tel?.servos || []) if (s.ok) q[s.joint] = s.q; return q; }

function buildTable() {
  const tb = $('#servo-table tbody'); tb.innerHTML = '';
  const cfg = S.robotCfg?.joints || S.model.joints.map(j => ({ name: j.name, id: '?' }));
  for (const [limb, re] of LIMBS) {
    tb.insertAdjacentHTML('beforeend', `<tr class="group-row"><td colspan="9">${limb}</td></tr>`);
    for (const j of cfg.filter(j => re.test(j.name))) {
      const tr = document.createElement('tr'); tr.dataset.joint = j.name;
      tr.innerHTML = `<td>${j.id}</td><td>${short(j.name)}</td>` + '<td></td>'.repeat(7);
      tr.onclick = () => openServo(j.name); tb.appendChild(tr);
    }
  }
}
function renderTelemetry() {
  const t = S.tel;
  const p = t?.power, i = t?.imu;
  // INA226 measures the battery current: + = battery discharging (powering Johnny), - = charging (charger on).
  // Show magnitudes; the direction is the colour + the badge.
  const st = p?.ok ? powerState(p.current_a) : null, cls = st ? PSTATE[st].cls : '';
  $('#p-v').textContent = p?.ok ? fmt(p.bus_v, 2) : '–';
  $('#p-a').textContent = p?.ok ? fmt(Math.abs(p.current_a), 2) : '–';
  $('#p-w').textContent = p?.ok ? fmt(Math.abs(p.power_w), 1) : '–';
  for (const id of ['#p-a', '#p-w']) $(id).className = cls;
  $('#p-state').textContent = st ? PSTATE[st].label : ''; $('#p-state').className = 'pstate ' + cls;
  $('#p-wh').textContent = p?.ok ? fmt(Math.abs(p.energy_wh), 3) : '–';
  $('#p-wh').className = p?.ok ? (p.energy_wh < -1e-4 ? 'chg' : p.energy_wh > 1e-4 ? 'dis' : '') : '';
  $('#p-wh-l').textContent = p?.ok && p.energy_wh < -1e-4 ? 'Wh in' : p?.ok && p.energy_wh > 1e-4 ? 'Wh out' : 'Wh';
  $('#p-batt').textContent = p?.ok ? `battery ~${fmt(batteryPct(p.bus_v), 0)}% (3S, ${fmt(p.bus_v / 3, 2)} V/cell` +
    (st === 'chg' ? ', charging: reads high until the charger is off)' : st === 'dis' ? ', under load)' : ')') : '';
  $('#i-r').textContent = i?.ok ? fmt(i.rpy_deg[0]) : '–'; $('#i-p').textContent = i?.ok ? fmt(i.rpy_deg[1]) : '–'; $('#i-y').textContent = i?.ok ? fmt(i.rpy_deg[2]) : '–';
  $('#i-extra').textContent = i?.ok ? `gyro ${i.gyro.map(v => fmt(v, 2)).join(' ')} rad/s · |a| ${fmt(Math.hypot(...i.accel), 2)} m/s²` : (i?.error || 'no data');
  const sy = t?.system;
  $('#sys-line').textContent = sy ? ['Pi', sy.cpu_temp_c != null && `${sy.cpu_temp_c} °C`, sy.wifi_dbm != null && `WiFi ${sy.wifi_dbm} dBm`,
    sy.load1 != null && `load ${sy.load1}`, `up ${Math.floor(sy.uptime_s / 60)} min`].filter(Boolean).join(' · ') : '';
  drawSpark();
  let n = 0, hot = 0;
  for (const tr of $$('#servo-table tbody tr[data-joint]')) {
    const s = S.telByJoint[tr.dataset.joint], c = tr.children;
    tr.classList.toggle('sel', S.popJoint === tr.dataset.joint);
    if (!s || !s.ok) { tr.classList.add('dead'); for (let k = 2; k < 9; k++) c[k].textContent = '–'; c[8].innerHTML = s ? '<span class="st-bad">no reply</span>' : '–'; continue; }
    tr.classList.remove('dead'); n++;
    c[2].textContent = fmt(deg(s.q)); c[3].textContent = s.torque ? fmt(deg(s.q_goal)) : 'free';
    c[4].textContent = fmt(s.load, 0); c[5].textContent = fmt(s.current_ma, 0); c[6].textContent = fmt(s.voltage, 1);
    c[7].textContent = s.temp; c[7].className = s.temp >= 60 ? 'hot' : s.temp >= 50 ? 'warm' : '';
    if (s.temp >= 60) hot++;
    c[8].innerHTML = s.status ? `<span class="st-bad" title="${statusText(s.status)}">${s.status}</span>` : '<span class="st-ok">ok</span>';
  }
  $('#servo-summary').textContent = t ? `${n}/18 replying${hot ? ` · ${hot} hot` : ''} · bus errors ${Object.values(t.bus_errors || {}).join('/')}` : 'no robot';
}
function statusText(st) { return Object.entries(S.statusBits).filter(([b]) => st & (1 << b)).map(([, n]) => n).join(', ') || 'ok'; }
const PSTATE = { chg: { cls: 'chg', label: '▲ charging' }, dis: { cls: 'dis', label: '▼ discharging' }, idl: { cls: 'idl', label: 'idle' } };
// 30 mA dead band with hysteresis so noise around 0 A does not flicker the state
function powerState(a) {
  const prev = S.pstate, on = 0.03, off = 0.015;
  S.pstate = a < -on ? 'chg' : a > on ? 'dis' : (prev === 'chg' && a < -off) ? 'chg' : (prev === 'dis' && a > off) ? 'dis' : 'idl';
  return S.pstate;
}
function drawSpark() {
  const cv = $('#spark-power'), ctx = cv.getContext('2d'), dpr = devicePixelRatio;
  const w = cv.width = cv.clientWidth * dpr, h = cv.height = 46 * dpr;
  ctx.clearRect(0, 0, w, h);
  const d = S.powerHist; if (d.length < 2) return;
  // magnitude of power, each segment coloured by direction: green charging, amber discharging
  const css = getComputedStyle(document.documentElement), col = {
    chg: css.getPropertyValue('--ok').trim(), dis: css.getPropertyValue('--warn').trim(), idl: css.getPropertyValue('--fg3').trim() };
  const dirOf = v => v < -0.3 ? 'chg' : v > 0.3 ? 'dis' : 'idl';  // 0.3 W ~ 30 mA at 10.5 V, same dead band
  const mx = Math.max(...d.map(Math.abs)) * 1.15 || 1;
  const top = 14 * dpr, X = k => k / 299 * w, Y = v => h - Math.abs(v) / mx * (h - top - 2) - 2;  // headroom for labels
  ctx.lineWidth = 1.5 * dpr;
  for (let k = 1; k < d.length; k++) {
    const c = col[dirOf(d[k])];
    ctx.beginPath(); ctx.moveTo(X(k - 1), Y(d[k - 1])); ctx.lineTo(X(k), Y(d[k])); ctx.strokeStyle = c; ctx.stroke();
    ctx.globalAlpha = 0.14; ctx.fillStyle = c;
    ctx.beginPath(); ctx.moveTo(X(k - 1), h); ctx.lineTo(X(k - 1), Y(d[k - 1])); ctx.lineTo(X(k), Y(d[k])); ctx.lineTo(X(k), h); ctx.fill();
    ctx.globalAlpha = 1;
  }
  ctx.fillStyle = col.idl; ctx.font = `${10 * dpr}px sans-serif`; ctx.fillText(`${fmt(mx, 0)} W`, 2, 11 * dpr);
  ctx.textAlign = 'right'; let x = w - 2;
  for (const [k, t] of [['chg', '▲ charging'], ['dis', '▼ discharging']]) {
    ctx.fillStyle = col[k]; ctx.fillText(t, x, 11 * dpr); x -= ctx.measureText(t).width + 10 * dpr;
  }
  ctx.textAlign = 'left';
}
function renderLabels() {
  const on = $('#opt-labels').checked, M = METRICS[S.metric];
  for (const j of S.model.joints) {
    const s = S.telByJoint[j.name], el = labels[j.name].element, mk = markers[j.name];
    labels[j.name].visible = on;
    el.classList.toggle('sel', S.popJoint === j.name || S.selected === j.name);
    if (S.mode === 'pose') {
      el.innerHTML = `${short(j.name)} <small>${fmt(deg((S.shownQ || S.simQ)[j.name] || 0))}°</small>`; el.className = el.className.replace(' dead', '');
      el.style.borderLeftColor = S.selected === j.name ? '#4aa3ff' : '#6b7785'; mk.material.color.set(S.selected === j.name ? 0x4aa3ff : 0x8592a0);
      continue;
    }
    if (!s || !s.ok) { el.classList.add('dead'); el.innerHTML = `${short(j.name)} <small>${s ? 'no reply' : 'offline'}</small>`; mk.material.color.set(0x555b63); continue; }
    el.classList.remove('dead');
    const col = heat((M.get(s) - M.lo) / (M.hi - M.lo));
    el.style.borderLeftColor = '#' + col.getHexString(); mk.material.color.copy(col);
    const mv = M.get(s), full = S.popJoint === j.name || hoverJoint === j.name || $('#opt-detail').checked;
    el.title = `#${s.id} ${j.name}: ${fmt(deg(s.q))}°, ${s.temp}°C, load ${fmt(s.load, 0)}%, ${fmt(s.current_ma, 0)} mA, ${fmt(s.voltage, 1)} V`;
    el.innerHTML = full ? `${short(j.name)} <small>#${s.id}</small> ${fmt(deg(s.q))}° <small>${s.temp}°C · ${fmt(s.load, 0)}% · ${fmt(s.current_ma, 0)}mA</small>`
                        : `${short(j.name).replace(/^([LR]) (arm |)/, '$1 ')} ${fmt(deg(s.q), 0)}° <small>${fmt(mv, 0)}${M.unit}</small>`;
  }
}

// ------------------------------------------------------------------ servo popup
function cfgJoint(name) { return S.robotCfg?.joints.find(j => j.name === name); }
function modelJoint(name) { return S.model.joints.find(j => j.name === name); }
function openServo(name) {
  S.popJoint = name;
  const cj = cfgJoint(name), mj = modelJoint(name);
  $('#servo-pop').classList.remove('hidden');
  $('#sp-title').textContent = short(name);
  $('#sp-sub').textContent = cj ? `servo #${cj.id} · bus ${cj.bus} · sign ${cj.sign > 0 ? '+' : '−'} · zero ${cj.zero_ticks} · square ${sqDeg(name)}°` : 'not connected';
  $('#sp-zero-sq').textContent = `q = ${sqDeg(name) > 0 ? '+' : ''}${sqDeg(name)}°`;
  const lo = cj ? cj.min_deg : deg(mj.range[0]), hi = cj ? cj.max_deg : deg(mj.range[1]);
  Object.assign($('#sp-range'), { min: lo, max: hi });
  const s = S.telByJoint[name];
  const cur = s?.ok ? deg(s.torque ? s.q_goal : s.q) : 0;
  $('#sp-range').value = cur; $('#sp-deg').value = cur.toFixed(1); $('#sp-ticks').value = s?.ticks ?? 2048;
  $('#sp-regs').innerHTML = '<p class="hint">Press “Read all” to load the register table.</p>';
  $('#sp-zero-res').textContent = '';
  fillCfgTab();
  updatePopLive();
}
// square pose = the servo zeros (strict 0/90 deg); MJCF q = 0 is the tuned balance pose, a little bent from it
const sqDeg = name => cfgJoint(name)?.square_deg ?? modelJoint(name)?.square_deg ?? 0;
// ---- ⚙ Settings tab: joint ↔ servo ID, direction, zero, limits, optional startup / rest positions
const CF = { id: '#cf-id', bus: '#cf-bus', sign: '#cf-sign', zero_ticks: '#cf-zero', min_deg: '#cf-min', max_deg: '#cf-max',
             startup_deg: '#cf-start', rest_deg: '#cf-rest', square_deg: '#cf-square' };
function fillCfgTab() {
  const cj = cfgJoint(S.popJoint);
  const buses = Object.keys(S.robotCfg?.buses || {});
  $('#cf-bus').innerHTML = buses.map(b => `<option>${b}</option>`).join('');
  $$('.cf-busrow').forEach(e => e.classList.toggle('hidden', buses.length < 2));
  $('#cf-msg').textContent = '';
  if (!cj) return;
  for (const [k, sel] of Object.entries(CF)) { $(sel).value = cj[k] ?? ''; $(sel).classList.remove('dirty'); }
  idNote();
}
function cfgForm() {
  const num = sel => $(sel).value.trim() === '' ? null : +$(sel).value;
  return { id: num('#cf-id'), bus: $('#cf-bus').value, sign: +$('#cf-sign').value, zero_ticks: num('#cf-zero'),
           min_deg: num('#cf-min'), max_deg: num('#cf-max'), startup_deg: num('#cf-start'), rest_deg: num('#cf-rest'),
           square_deg: num('#cf-square') ?? 0 };
}
function idNote() {
  const id = +$('#cf-id').value, other = S.robotCfg?.joints.find(j => j.id === id && j.name !== S.popJoint);
  const live = S.telById?.[id];
  $('#cf-id-note').textContent = other ? `⚠ also mapped to ${short(other.name)}` : live?.ok ? 'answering' : live ? 'not answering' : '';
  $('#cf-id-note').style.color = other ? 'var(--warn)' : '';
}
for (const sel of Object.values(CF)) $(sel).addEventListener('input', () => {
  const k = Object.keys(CF).find(k => CF[k] === sel), cj = cfgJoint(S.popJoint);
  $(sel).classList.toggle('dirty', String(cj?.[k] ?? '') !== $(sel).value); if (sel === '#cf-id') idNote();
});
$('#cf-wiggle').onclick = async () => {
  const id = +$('#cf-id').value;
  if (!confirm(`Wiggle servo #${id}? It turns on torque and moves about ±4° around where it is, twice. Keep hands clear.`)) return;
  await call('wiggle', { id }, `servo #${id} wiggled: is it ${short(S.popJoint)}?`);
};
for (const b of $$('.cf-cap')) b.onclick = async () => {
  // present raw ticks of the ID in the form, converted with the zero/direction in the form (what Save will store)
  const f = cfgForm(); if (f.zero_ticks == null) return toast('set zero ticks first', true);
  const r = await call('read_reg', { id: f.id, addr: 56 });
  const v = f.sign * (r.value - f.zero_ticks) * 360 / 4096;
  $('#' + b.dataset.f).value = v.toFixed(1); $('#' + b.dataset.f).dispatchEvent(new Event('input'));
};
for (const b of $$('.cf-clear')) b.onclick = () => { $('#' + b.dataset.f).value = ''; $('#' + b.dataset.f).dispatchEvent(new Event('input')); };
$('#cf-mjcf').onclick = () => {
  const mj = modelJoint(S.popJoint);
  $('#cf-min').value = deg(mj.range[0]).toFixed(1); $('#cf-max').value = deg(mj.range[1]).toFixed(1);
  ['#cf-min', '#cf-max'].forEach(s => $(s).dispatchEvent(new Event('input')));
};
$('#cf-save').onclick = async () => {
  const cj = cfgJoint(S.popJoint), f = cfgForm(), fields = {};
  // only what changed: angles you did not touch are kept on the same physical position if zero/direction change
  for (const k of Object.keys(CF)) if ((cj[k] ?? null) !== f[k]) fields[k] = f[k];
  if (!Object.keys(fields).length) return toast('nothing changed');
  if (f.id == null || f.zero_ticks == null || f.min_deg == null || f.max_deg == null) return toast('ID, zero, min and max are required', true);
  if (f.min_deg >= f.max_deg) return toast('min must be below max', true);
  for (const k of ['startup_deg', 'rest_deg']) if (f[k] != null && (f[k] < f.min_deg || f[k] > f.max_deg))
    if (!confirm(`${k === 'startup_deg' ? 'Startup' : 'Rest'} ${f[k]}° is outside ${f.min_deg}..${f.max_deg}°; it will be clamped to the limit. Save anyway?`)) return;
  const clash = S.robotCfg.joints.find(j => j.id === f.id && j.name !== S.popJoint);
  if (clash && !confirm(`ID ${f.id} is already mapped to ${short(clash.name)}. Save anyway? (then fix ${short(clash.name)} too)`)) return;
  const j = await call('update_joint', { name: S.popJoint, fields }, `${short(S.popJoint)}: saved on the robot`);
  Object.assign(cj, j); buildTable(); const tab = 'cfg'; openServo(S.popJoint);
  $(`.pop-tabs [data-tab=${tab}]`).click();
  $('#cf-msg').textContent = 'saved: ' + Object.keys(fields).join(', ');
};
// ---- startup / rest pose buttons (never automatic)
for (const [btn, pose] of [['#btn-pose-startup', 'startup'], ['#btn-pose-rest', 'rest']]) $(btn).onclick = async () => {
  const key = pose + '_deg', js = (S.robotCfg?.joints || []).filter(j => j[key] != null);
  if (!js.length) return toast(`no joint has a ${pose} position yet: click a joint → ⚙ Settings`, true);
  if (!confirm(`Move ${js.length} joint${js.length > 1 ? 's' : ''} slowly to the ${pose} pose? The others hold where they are.\n\nMake sure Johnny is supported and clear.`)) return;
  await call('go_pose', { pose }, `moving to the ${pose} pose…`);
};
const nudge = async d => {
  const s = S.telByJoint[S.popJoint]; if (!s?.ok) return toast('no telemetry for this servo', true);
  const target = deg(s.torque ? s.q_goal : s.q) + d;
  await call('set_position', { id: popId(), deg: target, speed: 300, acc: 20 }, `→ ${fmt(target)}° — does the 3D joint turn the same way?`);
};
$('#sp-nudge-p').onclick = () => nudge(5);
$('#sp-nudge-m').onclick = () => nudge(-5);
$('#btn-rec').onclick = async () => {
  const on = $('#btn-rec').classList.toggle('rec');
  const r = await call(on ? 'studio.record_start' : 'studio.record_stop', {});
  $('#btn-rec').textContent = on ? '■ Stop rec' : '● Rec';
  toast(on ? `recording → ${r.file}` : `saved ${r.file} (${r.rows} rows)`, false, 5000);
};
$('#btn-scan').onclick = async () => {
  toast('scanning IDs 0–253 on every bus…');
  const r = await call('scan', {});
  const mapped = new Set((S.robotCfg?.joints || []).map(j => j.id));
  toast(Object.entries(r).map(([b, ids]) => `${b}: ${ids.join(', ') || 'none'}${ids.some(i => !mapped.has(i)) ? ' (unmapped: ' + ids.filter(i => !mapped.has(i)).join(',') + ')' : ''}`).join(' · '));
};
function updatePopLive() {
  const s = S.telByJoint[S.popJoint];
  const cells = s?.ok ? [['position', `${fmt(deg(s.q))}°`], ['raw ticks', s.ticks], ['goal', s.torque ? `${fmt(deg(s.q_goal))}°` : 'torque off'],
    ['speed', `${fmt(deg(s.speed), 0)}°/s`], ['load', `${fmt(s.load, 0)}%`], ['current', `${fmt(s.current_ma, 0)} mA`],
    ['voltage', `${fmt(s.voltage, 1)} V`], ['temp', `${s.temp} °C`]] : [['status', s ? 'no reply' : 'offline']];
  $('#sp-live').innerHTML = cells.map(([k, v]) => `<div>${k}<b>${v}</b></div>`).join('') +
    (s?.ok && s.status ? `<div style="grid-column: span 4;color:var(--bad)">error bits: ${statusText(s.status)}</div>` : '');
}
const popId = () => cfgJoint(S.popJoint)?.id;
function drawPopChart() {
  const cv = $('#sp-chart'); if (!cv || !S.popJoint) return;
  const ctx = cv.getContext('2d'), dpr = devicePixelRatio;
  const w = cv.width = cv.clientWidth * dpr, h = cv.height = 70 * dpr; ctx.clearRect(0, 0, w, h);
  const d = S.hist[S.popJoint] || []; if (d.length < 2) return;
  const now = performance.now() / 1000, X = t => (1 - (now - t) / 20) * w;
  const angs = d.flatMap(r => r[2] === null ? [r[1]] : [r[1], r[2]]);
  let lo = Math.min(...angs), hi = Math.max(...angs); if (hi - lo < 10) { const m = (hi + lo) / 2; lo = m - 5; hi = m + 5; }
  const Y = v => h - 4 * dpr - (v - lo) / (hi - lo) * (h - 8 * dpr);
  const cmax = Math.max(100, ...d.map(r => Math.abs(r[3]))), YC = v => h - 2 * dpr - Math.abs(v) / cmax * (h - 4 * dpr);
  const line = (col, f, dash) => { ctx.strokeStyle = col; ctx.lineWidth = 1.5 * dpr; ctx.setLineDash(dash ? [4 * dpr, 3 * dpr] : []); ctx.beginPath();
    let pen = false; for (const r of d) { const y = f(r); if (y === null) { pen = false; continue; } pen ? ctx.lineTo(X(r[0]), y) : ctx.moveTo(X(r[0]), y); pen = true; } ctx.stroke(); };
  line('rgba(227,163,58,.55)', r => YC(r[3]));
  line('#8592a0', r => r[2] === null ? null : Y(r[2]), true);
  line('#4aa3ff', r => Y(r[1]));
  ctx.setLineDash([]); ctx.fillStyle = '#6b7785'; ctx.font = `${10 * dpr}px sans-serif`;
  ctx.fillText(`${fmt(hi, 0)}°`, 2, 10 * dpr); ctx.fillText(`${fmt(lo, 0)}°`, 2, h - 3 * dpr);
  ctx.textAlign = 'right'; ctx.fillText(`${fmt(cmax, 0)} mA`, w - 2, 10 * dpr); ctx.textAlign = 'left';
}
$('#sp-close').onclick = () => { $('#servo-pop').classList.add('hidden'); S.popJoint = null; };
$$('.pop-tabs button').forEach(b => b.onclick = () => {
  $$('.pop-tabs button').forEach(x => x.classList.toggle('active', x === b));
  $$('.pop-body').forEach(x => x.classList.toggle('hidden', x.dataset.tab !== b.dataset.tab));
});
$('#sp-range').oninput = e => $('#sp-deg').value = (+e.target.value).toFixed(1);
$('#sp-deg').oninput = e => $('#sp-range').value = e.target.value;
$('#sp-go').onclick = () => call('set_position', { id: popId(), deg: +$('#sp-deg').value, speed: +$('#sp-speed').value, acc: +$('#sp-acc').value }, `→ ${$('#sp-deg').value}°`);
$('#sp-go-ticks').onclick = () => call('set_position', { id: popId(), ticks: +$('#sp-ticks').value, speed: +$('#sp-speed').value, acc: +$('#sp-acc').value }, `→ ${$('#sp-ticks').value} ticks`);
$('#sp-torque-on').onclick = () => call('torque', { ids: [popId()], on: true }, 'torque on');
$('#sp-torque-off').onclick = () => call('torque', { ids: [popId()], on: false }, 'torque off');
$('#sp-read-all').onclick = async () => {
  const id = popId(), vals = await call('read_all_regs', { id });
  const rows = Object.entries(S.registers).map(([a, r]) => {
    const v = vals[a], w = r.access.includes('W');
    return `<tr class="${r.area === 'EEPROM' ? 'eeprom' : ''}" data-addr="${a}"><td>${a}</td><td>${r.name}</td><td>${v}</td>
      <td>${w ? `<input type="number" value="${v}">` : ''}</td><td>${w ? '<button class="small">Write</button>' : ''}</td><td class="desc" title="${r.desc}">${r.desc}</td></tr>`;
  }).join('');
  $('#sp-regs').innerHTML = `<table><thead><tr><th>addr</th><th>register</th><th>value</th><th>new</th><th></th><th>notes</th></tr></thead><tbody>${rows}</tbody></table>`;
  $$('#sp-regs tr[data-addr]').forEach(tr => {
    const inp = $('input', tr), btn = $('button', tr); if (!btn) return;
    inp.oninput = () => tr.classList.toggle('changed', inp.value != tr.children[2].textContent);
    btn.onclick = async () => {
      const addr = +tr.dataset.addr, r = S.registers[addr], value = +inp.value;
      if (r.area === 'EEPROM' && !confirm(`Write ${r.name} = ${value} to servo #${id} EEPROM?`)) return;
      if ((addr === 5 || addr === 6) && !confirm(`Changing ${r.name} re-addresses servo #${id}. You will need to update robot_config.json. Continue?`)) return;
      await call('write_reg', { id, addr, value }, `${r.name} ← ${value}`);
      if (addr !== 5 && addr !== 6) { const rb = await call('read_reg', { id, addr }); tr.children[2].textContent = rb.value; tr.classList.remove('changed'); }
    };
  });
};
$('#sp-zero').onclick = async () => {
  const method = $('input[name=zm]:checked').value, id = popId();
  if (!confirm(`Is ${short(S.popJoint)} (servo #${id}) in its SQUARE pose now? Its current position becomes the servo zero = ${sqDeg(S.popJoint)}° in the model, using ${method === 'servo' ? 'servo EEPROM calibration' : 'software zero'}.`)) return;
  const r = await call('set_zero', { id, method }, 'zero set');
  $('#sp-zero-res').textContent = `done: zero_ticks (MJCF 0°) = ${r.zero_ticks}, present = ${r.present} (= ${r.square_deg}°)`;
  const cj = cfgJoint(S.popJoint); if (cj) cj.zero_ticks = r.zero_ticks;
};
// draggable popup
{ const pop = $('#servo-pop'), head = $('.pop-head', pop); let d = null;
  head.onpointerdown = e => { if (e.target.tagName === 'BUTTON') return; d = [e.clientX - pop.offsetLeft, e.clientY - pop.offsetTop]; head.setPointerCapture(e.pointerId); };
  head.onpointermove = e => { if (d) { pop.style.left = (e.clientX - d[0]) + 'px'; pop.style.top = (e.clientY - d[1]) + 'px'; } };
  head.onpointerup = () => d = null; }

// ------------------------------------------------------------------ pose mode: sliders
function buildSliders() {
  const box = $('#sliders'); box.innerHTML = '';
  for (const [limb, re] of LIMBS) {
    const div = document.createElement('div'); div.className = 'limb'; div.innerHTML = `<h4>${limb}</h4>`;
    for (const j of S.model.joints.filter(j => re.test(j.name))) {
      const row = document.createElement('div'); row.className = 'sl'; row.dataset.joint = j.name;
      row.innerHTML = `<label title="${j.name}${j.limited ? '' : ' (no limit in MJCF)'}">${short(j.name).replace(/^[LR] /, '')}</label>
        <input type="range" min="${deg(j.range[0])}" max="${deg(j.range[1])}" step="0.5" value="0"><span class="v">0.0°</span>`;
      const inp = $('input', row);
      inp.oninput = () => { S.simQ[j.name] = rad(+inp.value); onSimChanged(); };
      $('label', row).onclick = () => selectSlider(j.name);
      row.ondblclick = () => { S.simQ[j.name] = 0; syncSliders(); onSimChanged(); };
      div.appendChild(row);
    }
    box.appendChild(div);
  }
}
function syncSliders() {
  for (const row of $$('#sliders .sl')) {
    const v = deg(S.simQ[row.dataset.joint] || 0);
    $('input', row).value = v; $('.v', row).textContent = fmt(v) + '°';
  }
}
function selectSlider(name) {
  S.selected = S.selected === name ? null : name;
  $$('#sliders .sl').forEach(r => r.classList.toggle('sel', r.dataset.joint === S.selected));
}
let mirrorT = 0, mirrorPending = false;
function onSimChanged() {
  syncSliders();
  if (S.activeKf >= 0 && !S.simPlay) { S.gesture.keyframes[S.activeKf].q = { ...S.simQ }; }
  if ($('#opt-mirror').checked && S.link === 'connected') {
    const now = performance.now();
    if (now - mirrorT > 50) {
      mirrorT = now;
      // only joints that changed since the last send (never re-command joints the user didn't touch)
      const q = {}; for (const [n, v] of Object.entries(S.simQ)) if (Math.abs(v - (S.mirrorSent[n] ?? NaN)) > 1e-4 || !(n in S.mirrorSent)) q[n] = v;
      if (Object.keys(q).length) { Object.assign(S.mirrorSent, q); rpc('set_joints', { q, torque_on: true }).catch(e => toast(e.message, true)); }
    }
    else if (!mirrorPending) { mirrorPending = true; setTimeout(() => { mirrorPending = false; onSimChanged(); }, 60); }
  }
}
$('#opt-mirror').onchange = e => {
  if (!e.target.checked) return;
  const rq = robotQ();
  if (!Object.keys(rq).length) { e.target.checked = false; return toast('no robot telemetry yet', true); }
  if (!confirm('Mirror to robot: the sliders first jump to the robot\'s current pose (nothing moves). From then on every joint you move is sent to the robot (torque on for that joint). Continue?')) { e.target.checked = false; return; }
  // start from the robot's pose so enabling mirror never moves anything; only touched joints are streamed
  Object.assign(S.simQ, rq); S.mirrorSent = { ...S.simQ }; S.activeKf = -1; renderTimeline(); syncSliders();
};
$('#btn-pose-zero').onclick = () => { for (const j of S.model.joints) S.simQ[j.name] = 0; onSimChanged(); };
$('#btn-pose-square').onclick = () => { for (const j of S.model.joints) S.simQ[j.name] = sqDeg(j.name) * Math.PI / 180; onSimChanged(); };
$('#btn-pose-from-robot').onclick = () => {
  const q = robotQ(); if (!Object.keys(q).length) return toast('no robot telemetry', true);
  Object.assign(S.simQ, q); onSimChanged(); toast('pose copied from robot');
};
$('#btn-teach').onclick = async () => {
  if (!confirm('Torque OFF on all servos so you can pose Johnny by hand. Support the robot first! Continue?')) return;
  await call('torque', { ids: 'all', on: false }, 'torque off — pose by hand, then “From robot” + “+ Keyframe”');
};

// mirror: the mirrored joint angle sign comes from the MJCF axes. Johnny's CAD frame has x = left/right, so the
// sagittal mirror is R = diag(-1,1,1); a rotation axis is a pseudo-vector, so it maps to -R·a. sign = dot(a_R, -R·a_L).
let mirrorSign = null;
function computeMirror() {
  const { Q } = fk(S.model, {}); mirrorSign = {};
  const ax = j => qrot(Q[j.body], j.axis);
  for (const j of S.model.joints) {
    if (!j.name.startsWith('left-')) continue;
    const r = S.model.joints.find(k => k.name === 'right-' + j.name.slice(5)); if (!r) continue;
    const a = ax(j), b = ax(r), m = [a[0], -a[1], -a[2]];
    mirrorSign[j.name.slice(5)] = Math.sign(b[0] * m[0] + b[1] * m[1] + b[2] * m[2]) || 1;
  }
}
function mirrorPose(from) {
  if (!mirrorSign) computeMirror();
  const to = from === 'left' ? 'right' : 'left';
  for (const [part, sg] of Object.entries(mirrorSign)) S.simQ[`${to}-${part}`] = sg * (S.simQ[`${from}-${part}`] || 0);
  onSimChanged();
}
$('#btn-mirror-lr').onclick = () => mirrorPose('left');
$('#btn-mirror-rl').onclick = () => mirrorPose('right');

// record by demonstration: sample the robot while it is moved by hand, then keep only the poses needed to
// reproduce the motion within `tol` (Ramer-Douglas-Peucker over all joints, max-norm, in radians).
function rdp(samples, tol) {
  const keep = new Set([0, samples.length - 1]);
  const names = Object.keys(samples[0][1]);
  const rec = (a, b) => {
    let worst = 0, idx = -1; const [ta, qa] = samples[a], [tb, qb] = samples[b];
    for (let i = a + 1; i < b; i++) {
      const [t, q] = samples[i], u = (t - ta) / (tb - ta);
      const e = Math.max(...names.map(n => Math.abs(q[n] - (qa[n] + (qb[n] - qa[n]) * u))));
      if (e > worst) { worst = e; idx = i; }
    }
    if (worst > tol) { keep.add(idx); rec(a, idx); rec(idx, b); }
  };
  rec(0, samples.length - 1);
  return [...keep].sort((x, y) => x - y).map(i => samples[i]);
}
$('#btn-demo').onclick = async () => {
  if (!S.demo) {
    if (S.link !== 'connected') return toast('connect to the robot first', true);
    if (!confirm('Record demo: torque goes OFF on all servos (support Johnny!). Move the limbs by hand, then press “■ Stop demo”.')) return;
    await call('torque', { ids: 'all', on: false });
    S.demo = { samples: [] }; $('#btn-demo').textContent = '■ Stop demo'; $('#btn-demo').classList.add('rec');
    toast('recording — move Johnny by hand', false, 4000); return;
  }
  const smp = S.demo.samples.filter(s => Object.keys(s[1]).length); S.demo = null;
  $('#btn-demo').textContent = '● Record demo'; $('#btn-demo').classList.remove('rec');
  if (smp.length < 5) return toast('too short', true);
  const kept = rdp(smp, rad(3)).slice(1);   // first sample = start pose (the player's lead-in moves there)
  const t0 = smp[0][0];
  let prev = 0;
  S.gesture = { name: 'demo ' + new Date().toTimeString().slice(0, 5), keyframes: kept.map(([t, q]) => {
    const tt = t - t0, dt = Math.max(0.1, +(tt - prev).toFixed(2)); prev = tt; return { dt, q: { ...q } }; }) };
  $('#g-name').value = S.gesture.name; S.activeKf = -1; renderTimeline();
  toast(`demo: ${smp.length} samples → ${kept.length} keyframes (3° tolerance). Run ⚖ Physics check before playing.`, false, 7000);
};

// ------------------------------------------------------------------ gestures
function kfTimes() { let t = 0; return S.gesture.keyframes.map(k => (t += k.dt)); }
function renderTimeline() {
  const tl = $('#g-timeline'); tl.innerHTML = '';
  if (!S.gesture.keyframes.length) { tl.innerHTML = '<span class="kf-empty">No keyframes yet — pose the sliders and press “+ Keyframe”.</span>'; return; }
  const ts = kfTimes();
  S.gesture.keyframes.forEach((k, i) => {
    const d = document.createElement('div'); d.className = 'kf' + (i === S.activeKf ? ' active' : '');
    d.innerHTML = `<span class="x" title="delete">✕</span><b>#${i + 1}</b><span class="t">t = ${fmt(ts[i], 2)} s</span><br>
      <label>+<input type="number" step="0.1" min="0.1" value="${k.dt}"> s</label>`;
    d.onclick = e => {
      if (e.target.tagName === 'INPUT') return;
      if (e.target.classList.contains('x')) { S.gesture.keyframes.splice(i, 1); S.activeKf = -1; renderTimeline(); return; }
      S.activeKf = S.activeKf === i ? -1 : i;
      if (S.activeKf >= 0) { S.simQ = { ...S.simQ, ...k.q }; syncSliders(); onSimChanged(); }
      renderTimeline();
    };
    $('input', d).onchange = e => { k.dt = Math.max(0.1, +e.target.value); renderTimeline(); };
    tl.appendChild(d);
  });
}
$('#g-add').onclick = () => {
  const k = { dt: Math.max(0.1, +$('#g-dt').value || 1), q: { ...S.simQ } };
  const at = S.activeKf >= 0 ? S.activeKf + 1 : S.gesture.keyframes.length;
  S.gesture.keyframes.splice(at, 0, k); S.activeKf = -1; renderTimeline();
};
$('#g-dup').onclick = () => {
  if (S.activeKf < 0) return toast('select a keyframe first', true);
  const k = S.gesture.keyframes[S.activeKf];
  S.gesture.keyframes.splice(S.activeKf + 1, 0, { dt: k.dt, q: { ...k.q } }); S.activeKf++; renderTimeline();
};
function gestureFile() {
  const sp = Math.max(0.1, +$('#g-speed').value || 1);
  const ts = kfTimes().map(t => t / sp);
  return { name: $('#g-name').value.trim() || 'gesture', lead_in: 1.0, loops: +$('#g-loops').value || 1, interp: 'min-jerk',
           joints: S.model.joints.map(j => j.name), units: 'rad',
           keyframes: S.gesture.keyframes.map((k, i) => ({ t: +ts[i].toFixed(3), q: Object.fromEntries(Object.entries(k.q).map(([n, v]) => [n, +v.toFixed(4)])) })) };
}
function loadGesture(g) {
  let prev = 0;
  S.gesture = { name: g.name, keyframes: g.keyframes.map(k => { const dt = +(k.t - prev).toFixed(3) || 0.1; prev = k.t; return { dt, q: { ...k.q } }; }) };
  $('#g-name').value = g.name; $('#g-loops').value = g.loops || 1; S.activeKf = -1; renderTimeline();
}
// same rule as the Pi player: first move is never faster than 1 rad/s peak (min-jerk), and at least lead_in
const leadIn = (g, q0) => { const k = g.keyframes[0]; const d = Math.max(0, ...Object.entries(k.q).map(([n, v]) => Math.abs(v - (q0[n] || 0))));
  return Math.max(g.lead_in, 1.875 * d / 1.0 - k.t); };
const minJerk = u => { u = Math.max(0, Math.min(1, u)); return u * u * u * (10 - 15 * u + 6 * u * u); };
$('#g-play-sim').onclick = () => {
  const g = gestureFile(); if (!g.keyframes.length) return toast('add keyframes first', true);
  // identical timeline to the Pi player: current pose at 0, keyframes shifted by lead_in, min-jerk between
  const times = [0], poses = [{ ...S.simQ }]; let last = { ...S.simQ };
  const lead = leadIn(g, S.simQ);
  for (const k of g.keyframes) { last = { ...last, ...k.q }; times.push(lead + k.t); poses.push({ ...last }); }
  S.activeKf = -1; renderTimeline();
  S.simPlay = { t0: performance.now(), times, poses, loops: g.loops, loop: 0 };
};
function stepSimPlay() {
  const p = S.simPlay; if (!p) return;
  const t = (performance.now() - p.t0) / 1000, T = p.times.at(-1);
  if (t > T) {
    if (++p.loop < p.loops) { p.t0 = performance.now(); p.times[0] = 0; p.poses[0] = { ...p.poses.at(-1) }; }
    else { S.simPlay = null; $('#g-progress div').style.width = '100%'; S.simQ = { ...p.poses.at(-1) }; onSimChanged(); return; }
  }
  let i = 0; while (i < p.times.length - 2 && t >= p.times[i + 1]) i++;
  const u = minJerk((t - p.times[i]) / (p.times[i + 1] - p.times[i]));
  for (const j of S.model.joints) { const a = p.poses[i][j.name] ?? 0, b = p.poses[i + 1][j.name] ?? a; S.simQ[j.name] = a + (b - a) * u; }
  syncSliders(); $('#g-progress div').style.width = (100 * t / T) + '%';
}
$('#g-physics').onclick = async () => {
  const g = gestureFile(); if (!g.keyframes.length) return toast('add keyframes first', true);
  $('#g-physics').disabled = true; $('#g-physics').textContent = '⚖ simulating…';
  try {
    const r = await call('studio.simulate', { gesture: g, start_q: { ...S.simQ } });
    S.physPlay = { t0: performance.now(), r, startQ: { ...S.simQ } }; S.simPlay = null; renderPhysics(r);
    S.physOk = { sig: JSON.stringify([g.keyframes, g.loops]), ok: !r.fell && !r.too_fast.length };
  } finally { $('#g-physics').disabled = false; $('#g-physics').textContent = '⚖ Physics check'; }
};
function renderPhysics(r) {
  const box = $('#g-physics-res'); box.classList.remove('hidden');
  const v = r.fell ? `<span class="bad">✗ Falls at t = ${fmt(r.fell_at, 2)} s</span>`
    : (r.too_fast.length ? `<span class="warn">⚠ Stays up, but faster than the servos can move</span>` : `<span class="ok">✓ Stays upright</span>`);
  const top = Object.entries(r.peak_torque).slice(0, 6);
  box.innerHTML = `<div class="verdict">${v}</div>
    max torso tilt ${fmt(r.max_tilt)}° · height drop ${fmt(r.height_drop * 1000, 0)} mm · foot slip ${fmt(r.slip * 1000, 0)} mm · ${fmt(r.duration, 1)} s
    ${r.too_fast.length ? `<div class="warn">needs > 4.7 rad/s: ${r.too_fast.map(short).join(', ')} — lengthen those keyframes</div>` : ''}
    ${r.saturated.length ? `<div class="hint">at the 3 N·m torque limit (normal for fast moves, watch it on legs): ${r.saturated.map(short).join(', ')}</div>` : ''}
    <div class="bars">${top.map(([n, t]) => `<span>${short(n)}</span><div class="bar"><i class="${t >= 0.98 * r.torque_limit ? 'sat' : ''}" style="width:${Math.min(100, 100 * t / r.torque_limit)}%"></i></div><span>${fmt(t, 2)} N·m</span>`).join('')}</div>
    <div class="hint">MuJoCo, johnny_e1.xml, kp 17 · 3 N·m · damping 0.64. Replaying in the viewport (with body motion).</div>`;
}
function stepPhysPlay() {
  const p = S.physPlay; if (!p) return null;
  const t = (performance.now() - p.t0) / 1000, k = Math.floor(t * p.r.fps);
  if (k >= p.r.frames.length) { S.physPlay = null; $('#g-progress div').style.width = '100%'; return null; }
  $('#g-progress div').style.width = (100 * k / p.r.frames.length) + '%';
  return p.r.frames[k];
}
$('#g-play-robot').onclick = async () => {
  const g = gestureFile(); if (!g.keyframes.length) return toast('add keyframes first', true);
  const sig = JSON.stringify([g.keyframes, g.loops]);
  const pc = S.physOk?.sig === sig ? (S.physOk.ok ? '✓ passed the physics check' : '⚠ FAILED the physics check') : '⚠ not physics-checked yet (⚖)';
  if (!confirm(`Play “${g.name}” (${fmt(leadIn(g, robotQ()) + g.keyframes.at(-1).t, 1)} s incl. lead-in) on the REAL robot?\n\n${pc}`)) return;
  S.gestureRobot = true; await call('play_gesture', { gesture: g }, 'playing on robot');
};
$('#g-stop').onclick = () => { S.simPlay = null; S.physPlay = null; if (S.link === 'connected') call('stop', {}, 'stopped'); };
$('#g-save').onclick = async () => { const r = await call('studio.save_gesture', { gesture: gestureFile() }); toast(`saved gestures/${r.file}`); refreshGestureFiles(r.file); };
$('#g-files').onchange = async e => { if (!e.target.value) return; loadGesture(await call('studio.load_gesture', { file: e.target.value })); };
$('#g-delete').onclick = async () => { const f = $('#g-files').value; if (!f || !confirm(`Delete ${f}?`)) return; await call('studio.delete_gesture', { file: f }, 'deleted'); refreshGestureFiles(); };
$('#g-new').onclick = () => { S.gesture = { name: 'gesture', keyframes: [] }; $('#g-name').value = 'gesture'; S.activeKf = -1; renderTimeline(); };
async function refreshGestureFiles(sel) {
  const fs = await rpc('studio.list_gestures').catch(() => []);
  $('#g-files').innerHTML = '<option value="">— load gesture —</option>' + fs.map(f => `<option value="${f.file}">${f.name} · ${f.keyframes} kf · ${fmt(f.duration, 1)} s</option>`).join('');
  if (sel) $('#g-files').value = sel;
}
function onEvent(m) {
  if (m.event === 'overtemp') toast(`⚠ ${short(m.joint)} (servo #${m.id}) is at ${m.temp} °C (warn ≥ ${m.limit} °C)`, true, 8000);
  if (m.event === 'power') toast(m.action === 'shutdown' ? 'Pi is shutting down: wait ~20 s (green LED stops blinking) before switching the power off' : 'Pi is rebooting: the studio reconnects by itself in about a minute', false, 10000);
  if (m.event === 'gesture_started') toast(`robot: ${m.name} started (${fmt(m.duration, 1)} s)`);
  if (m.event === 'gesture_done' || m.event === 'gesture_stopped') { S.gestureRobot = false; $('#g-progress div').style.width = m.event === 'gesture_done' ? '100%' : '0'; toast(`robot: ${m.name} ${m.event.split('_')[1]}`); }
}

// ------------------------------------------------------------------ top bar / modes
$$('#tabs button').forEach(b => b.onclick = () => setMode(b.dataset.mode));
function setMode(mode) {
  S.mode = mode;
  $$('#tabs button').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
  $$('.mode-panel').forEach(p => p.classList.toggle('hidden', p.dataset.mode !== mode));
  $('#view-legend').style.display = mode === 'telemetry' ? '' : 'none';
}
$('#btn-connect').onclick = () => S.link === 'disconnected' ? call('studio.connect', { target: $('#target').value.trim() }) : call('studio.disconnect');
$('#btn-mock').onclick = () => call('studio.start_mock', {}, 'mock robot started');

// ---- Scan network: find Johnny agents on the local network (studio server probes port 8765, checks the hello)
async function connectTo(url, msg = '') {
  $('#target').value = url;
  if (S.link === 'connected' && S.target === url) return toast(`${msg}${msg ? ': ' : ''}already connected`);
  await call('studio.connect', { target: url }, `${msg}${msg ? ', ' : ''}connecting to ${url}`);
}
$('#btn-discover').onclick = async () => {
  // LAN (agents already on Wi-Fi) + Bluetooth (Johnnys waiting for Wi-Fi setup), searched at the same time
  const b = $('#btn-discover'), sel = $('#found');
  b.disabled = true; b.textContent = 'Scanning…';
  try {
    const r = await rpc('studio.discover');
    const f = r.found.filter(x => !x.mock), bl = r.ble || [], label = x => x.host ? `${x.host} (${x.ip})` : x.ip;
    for (const x of f) if (![...$('#targets').options].some(o => o.value === x.url))
      $('#targets').insertAdjacentHTML('afterbegin', `<option value="${x.url}">`);
    const bleNote = r.ble_error ? ` Bluetooth: ${r.ble_error}` : '';
    if (!f.length && !bl.length) {
      sel.classList.add('hidden');
      return toast(`No Johnny found on ${r.networks.join(', ') || 'this network'} (${r.scanned} addresses, ${r.seconds} s) or over Bluetooth. Is the Pi on and the agent running?${bleNote}`, true, 8000);
    }
    if (f.length === 1 && !bl.length) { sel.classList.add('hidden'); return connectTo(f[0].url, `Found ${label(f[0])}`); }
    S.bleFound = Object.fromEntries(bl.map(x => [x.address, x]));
    const esc = t => String(t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
    sel.innerHTML = `<option value="">${f.length + bl.length} found: pick one…</option>`
      + f.map(x => `<option value="${esc(x.url)}">${esc(label(x))}</option>`).join('')
      + bl.map(x => `<option value="ble:${esc(x.address)}">${esc(x.name)}: needs Wi-Fi (Bluetooth)</option>`).join('');
    sel.classList.remove('hidden'); sel.focus();
    toast(`${f.length} on the network${bl.length ? `, ${bl.length} waiting for Wi-Fi setup over Bluetooth` : ''}: pick one from the list${bleNote}`);
  } catch (e) { toast(e.message, true); }
  finally { b.disabled = false; b.textContent = 'Scan network'; }
};
$('#found').onchange = e => {
  const v = e.target.value; if (!v) return;
  e.target.classList.add('hidden');
  v.startsWith('ble:') ? openWifiSetup(v.slice(4)) : connectTo(v);
};

// ---- Wi-Fi setup over Bluetooth: the studio sends SSID + password (encrypted) to a Johnny in setup mode
function openWifiSetup(address) {
  S.wifiAddr = address;
  $('#wf-dev').textContent = S.bleFound?.[address]?.name || 'Johnny';
  $('#wf-msg').textContent = ''; $('#wf-msg').className = 'hint'; $('#wf-psk').value = '';
  $('#wf-send').disabled = false;
  $('#wifi-pop').classList.remove('hidden'); $('#wf-ssid').focus();
}
const wifiMsg = (t, cls = '') => { $('#wf-msg').textContent = t; $('#wf-msg').className = 'hint ' + cls; };
$('#wf-close').onclick = () => { $('#wifi-pop').classList.add('hidden'); $('#wf-psk').value = ''; };
$('#wf-show').onchange = e => { $('#wf-psk').type = e.target.checked ? 'text' : 'password'; };
$('#wf-form').onsubmit = async e => {
  e.preventDefault();
  const ssid = $('#wf-ssid').value, psk = $('#wf-psk').value;
  if (psk && (psk.length < 8 || psk.length > 63)) return wifiMsg('a Wi-Fi password is 8-63 characters', 'err');
  $('#wf-send').disabled = true; wifiMsg('connecting over Bluetooth…');
  try {
    const r = await rpc('studio.ble_wifi', { address: S.wifiAddr, ssid, psk });
    if (r.state !== 'connected') return wifiMsg(`Johnny could not join ${ssid}: ${r.error || r.state}`, 'err');
    $('#wf-psk').value = '';
    wifiMsg(`${r.host || 'Johnny'} joined ${r.ssid}${r.ip ? ` at ${r.ip}` : ''}`, 'ok');
    if (r.dry_run) return toast('dry run: Johnny did not change its Wi-Fi');
    if (r.ip) {
      setTimeout(() => $('#wifi-pop').classList.add('hidden'), 1500);
      await connectTo(`ws://${r.ip}:${r.port || 8765}`, `${r.host || 'Johnny'} is on ${r.ssid}`);
    }
  } catch (err) { wifiMsg(err.message, 'err'); }
  finally { $('#wf-send').disabled = false; }
};

// ---- Pi power: clean shutdown / reboot (protects the SD card)
$('#btn-power').onclick = e => { e.stopPropagation(); $('#power-menu').classList.toggle('hidden'); };
document.addEventListener('click', e => { if (!e.target.closest('#power-menu')) $('#power-menu').classList.add('hidden'); });
for (const b of $$('#power-menu button')) b.onclick = async () => {
  const action = b.dataset.action;
  $('#power-menu').classList.add('hidden');
  if (S.link !== 'connected') return toast('not connected to Johnny', true);
  if (S.mock) return toast('this is the mock robot: there is no Pi to shut down', true);
  const msg = action === 'shutdown'
    ? "Shut down Johnny's Raspberry Pi?\n\nAny gesture stops. Servos keep holding until you switch the power off, so support Johnny before you do.\nWait about 20 s (green LED stops blinking) before cutting the power."
    : "Reboot Johnny's Raspberry Pi?\n\nAny gesture stops. The studio reconnects by itself in about a minute.";
  if (!confirm(msg)) return;
  try { await rpc('power', { action }); } catch (e) { toast(e.message, true); }
};
$('#btn-torque-on').onclick = () => call('torque', { ids: 'all', on: true }, 'torque on (all)');
$('#btn-torque-off').onclick = () => confirm('Torque OFF on all servos — Johnny will go limp. Continue?') && call('torque', { ids: 'all', on: false }, 'torque off (all)');
$('#btn-view-reset').onclick = resetView;
$('#opt-metric').onchange = e => { S.metric = e.target.value; updateLegend(); };
async function refreshPorts() {
  const ports = await rpc('studio.ports').catch(() => []);
  $('#targets').innerHTML = ['ws://johnny.local:8765', 'ws://127.0.0.1:8767', ...ports.map(p => `serial:${p.device}@921600`)].map(v => `<option value="${v}">`).join('');
}

// ------------------------------------------------------------------ safety: E-STOP / keys / latency
async function estop(limp = false) {
  S.simPlay = null; S.physPlay = null; $('#opt-mirror').checked = false;
  if (S.link !== 'connected') return toast('not connected', true);
  await rpc('stop').catch(() => {});
  if (limp) await rpc('torque', { ids: 'all', on: false }).catch(() => {});
  toast(limp ? 'E-STOP: stopped + torque OFF' : 'STOP: holding position (Shift+Esc = torque off)', true);
}
$('#btn-estop').onclick = e => estop(e.shiftKey);
document.addEventListener('keydown', e => { if (e.key === 'Escape') { e.preventDefault(); estop(e.shiftKey); } });
setInterval(async () => {
  if (S.link !== 'connected') { $('#latency').textContent = ''; return; }
  const t0 = performance.now();
  try { await rpc('ping'); $('#latency').textContent = `${Math.round(performance.now() - t0)} ms`; } catch { $('#latency').textContent = '—'; }
}, 2000);
// battery: 3 cells, 3S1P, 21700 Li-ion (owner 2026-12-20). Open-circuit-ish: 3.0 V/cell empty .. 4.2 V/cell full, piecewise-linear on a typical curve
function batteryPct(v) {
  const c = v / 3, pts = [[3.0, 0], [3.3, 5], [3.5, 15], [3.6, 30], [3.7, 50], [3.8, 65], [3.9, 78], [4.0, 88], [4.1, 95], [4.2, 100]];
  if (c <= pts[0][0]) return 0; if (c >= 4.2) return 100;
  for (let i = 1; i < pts.length; i++) if (c <= pts[i][0]) { const [a, pa] = pts[i - 1], [b, pb] = pts[i]; return pa + (pb - pa) * (c - a) / (b - a); }
}

// ------------------------------------------------------------------ boot
let main, ghost;
async function boot() {
  const [model, blob] = await Promise.all([fetch('/model.json').then(r => r.json()), fetch('/meshes.bin').then(r => r.arrayBuffer())]);
  S.model = model;
  for (const j of model.joints) S.simQ[j.name] = 0;
  main = new RobotView(model, blob); main.centre();
  ghost = new RobotView(model, blob, { ghost: true }); ghost.root.position.copy(main.root.position); ghost.tilt.visible = false;
  buildMarkers(main); buildTable(); buildSliders(); renderTimeline(); updateLegend(); setMode('telemetry');
  $('#view-mode-badge').textContent = `${model.source.split('/').pop()} · ${model.joints.length} joints · ${model.geoms.length} meshes`;
  connectUI(); resize(); loop();
}
let lastUi = 0, physFrame = null;
const MJCF_POSE = {};  // every joint at 0 = the MJCF's own pose (qpos0)
// "follow robot": the 3D model copies the real joint angles (default); off = MJCF pose. Remembered per browser.
$('#opt-follow').checked = localStorage.getItem('followRobot') !== 'off';
$('#opt-follow').onchange = e => { localStorage.setItem('followRobot', e.target.checked ? 'on' : 'off');
  toast(e.target.checked ? '3D model follows the robot' : '3D model shows the MJCF pose (telemetry values still update)'); };
function loop() {
  requestAnimationFrame(loop);
  stepSimPlay();
  const rq = robotQ(), haveRobot = Object.keys(rq).length > 0;
  let A;
  if (S.mode === 'telemetry') { S.viewQ = !$('#opt-follow').checked ? MJCF_POSE : haveRobot ? rq : S.simQ; A = main.setPose(S.viewQ); ghost.tilt.visible = false; }
  else if ((physFrame = stepPhysPlay())) { A = main.setPose(physFrame.q, physFrame.root); S.shownQ = physFrame.q; ghost.tilt.visible = false; }
  else { S.shownQ = null; A = main.setPose(S.simQ); ghost.tilt.visible = haveRobot && $('#opt-ghost').checked; if (ghost.tilt.visible) ghost.setPose(rq); }
  placeMarkers(A);
  const imu = S.tel?.imu;
  if ($('#opt-imu').checked && $('#opt-follow').checked && imu?.ok && S.mode === 'telemetry') { main.tilt.rotation.set(rad(imu.rpy_deg[1]), 0, -rad(imu.rpy_deg[0])); }
  else main.tilt.rotation.set(0, 0, 0);
  const now = performance.now();
  if (now - lastUi > 100) { lastUi = now; renderTelemetry(); renderLabels(); drawPopChart(); }
  controls.update(); renderer.render(scene, camera); labelR.render(scene, camera);
}
boot().catch(e => { console.error(e); toast('boot failed: ' + e.message, true); });
window.studio = { onTelemetry, mirrorPose, computeMirror, get mirrorSign() { return mirrorSign; }, openServo, setMode, selectSlider, loadGesture, gestureFile, call };
