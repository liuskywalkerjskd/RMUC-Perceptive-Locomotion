"""Browser-based LAN remote driver for the RMUC2027 wheel-legged robot.

Runs the full MuJoCo/Warp physics + AMEPolicy inference + GPU EGL offscreen
renderer on this host and serves a zero-install HTML5/WebSocket cockpit to any
device (laptop, tablet, phone) on the same LAN.

usage:
  python drive_web.py [--port 8765] [--ckpt checkpoints/policy.pt]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import math
import os
import socket
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
import torch
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response


CAM_PRESETS = (
  ("chase", 2.35, -17.0, 56.0),
  ("wide",  3.30, -22.0, 48.0),
  ("close", 1.65, -13.0, 64.0),
)
_PRESET_IDX = {p[0]: i for i, p in enumerate(CAM_PRESETS)}

SPAWN_PRESETS = (
  ("sw_wall",   "SW Highland 43cm Wall",  -6.20, -2.45,    0.0),
  ("sw_corner", "SW Highland Corner",     -5.95, -3.78,   35.0),
  ("road_lip",  "Road Lip (Default)",     -9.78, -2.83,  -89.0),
  ("highland",  "NW Highland Lip",        -4.14,  3.79,  -40.0),
  ("fortress",  "Fortress Stairs",        -6.20,  0.00,    0.0),
  ("ripples",   "Ripples Lane",           -9.65, -6.60,    0.0),
  ("ramp_up",   "Ramp Up",                -6.00, -4.45,  180.0),
  ("plain",     "Open Plain",            -10.00, -2.00,    0.0),
)
_SPAWN_MAP = {k: (x, y, h) for k, _, x, y, h in SPAWN_PRESETS}


def _detect_lan_ips() -> list[str]:
  ips: list[str] = []
  try:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
      s.connect(("10.255.255.255", 1))
      ip = s.getsockname()[0]
      if ip and not ip.startswith(("127.", "198.18.", "198.19.")):
        ips.append(ip)
  except Exception:
    pass
  try:
    import subprocess
    out = subprocess.check_output(["hostname", "-I"], text=True, timeout=2)
    for tok in out.split():
      if "." in tok and not tok.startswith(("127.", "198.18.", "172.17.", "169.254.")):
        if tok not in ips:
          ips.append(tok)
  except Exception:
    pass
  return ips or ["127.0.0.1"]


def _build_grid_segments(nh, nk, no, nr, step: float = 0.5):
  def surface(x, y):
    j = np.clip(((x - no[0]) / nr).astype(int), 0, nh.shape[1] - 1)
    i = np.clip(((y - no[1]) / nr).astype(int), 0, nh.shape[0] - 1)
    return np.where(nk[i, j], nh[i, j], np.nan)

  x_lo = int(math.floor(no[0]))
  x_hi = int(math.ceil(no[0] + nh.shape[1] * nr))
  y_lo = int(math.floor(no[1]))
  y_hi = int(math.ceil(no[1] + nh.shape[0] * nr))
  segs = []
  for axis in (0, 1):
    k_lo, k_hi = (x_lo, x_hi) if axis == 0 else (y_lo, y_hi)
    t_lo, t_hi = (y_lo, y_hi) if axis == 0 else (x_lo, x_hi)
    ts = np.arange(t_lo, t_hi + 1e-6, step)
    for k in range(k_lo, k_hi + 1):
      xs = np.full_like(ts, float(k)) if axis == 0 else ts
      ys = ts if axis == 0 else np.full_like(ts, float(k))
      z = surface(xs, ys) + 0.012
      n = len(ts)
      i = 0
      while i < n - 1:
        if np.isnan(z[i]) or np.isnan(z[i + 1]) or abs(z[i + 1] - z[i]) > 0.04:
          i += 1
          continue
        s = i
        dz = float(z[s + 1] - z[s])
        e = s + 1
        while e < n - 1 and (e - s) < 16:
          if np.isnan(z[e + 1]) or abs(z[e + 1] - z[e]) > 0.04:
            break
          if abs((float(z[e + 1]) - float(z[s])) - dz * (e + 1 - s)) > 0.006:
            break
          e += 1
        p0 = np.array((xs[s], ys[s], z[s]), dtype=np.float64)
        p1 = np.array((xs[e], ys[e], z[e]), dtype=np.float64)
        segs.append((p0, p1, min(p0[0], p1[0]), max(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[1], p1[1])))
        i = e
  return segs


_GRID_ZERO = np.zeros(3, dtype=np.float64)
_GRID_EYE = np.eye(3, dtype=np.float64).flatten()
_GRID_RGBA = np.array((0.78, 0.82, 0.88, 0.45), dtype=np.float32)


def _draw_grid(scn, segs, cx: float, cy: float, half: float = 7.0):
  x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half
  line_t = mujoco.mjtGeom.mjGEOM_LINE
  for p0, p1, lx0, lx1, ly0, ly1 in segs:
    if lx1 < x0 or lx0 > x1 or ly1 < y0 or ly0 > y1:
      continue
    if scn.ngeom >= scn.maxgeom:
      break
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, line_t, _GRID_ZERO, _GRID_ZERO, _GRID_EYE, _GRID_RGBA)
    mujoco.mjv_connector(g, line_t, 1.0, p0, p1)
    scn.ngeom += 1


def _build_html() -> bytes:
  options = "\n".join(
    f'<option value="{k}">{label} ({x:+.2f}, {y:+.2f})</option>'
    for k, label, x, y, _ in SPAWN_PRESETS
  )
  html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>RMUC2027 LAN Remote Drive</title>
<style>
  * {{ box-sizing: border-box; user-select: none; -webkit-user-select: none; }}
  html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #0c0f14; color: #eef2f7; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; overflow: hidden; }}
  #wrap {{ position: relative; width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; background: #080a0e; }}
  canvas {{ width: 100%; height: 100%; object-fit: contain; display: block; cursor: crosshair; touch-action: none; }}
  .hud {{ position: absolute; pointer-events: none; padding: 8px 12px; background: rgba(12, 16, 24, 0.72); border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 8px; backdrop-filter: blur(4px); font-size: 13px; line-height: 1.45; }}
  #hud-tl {{ top: 10px; left: 10px; }}
  #hud-tr {{ top: 10px; right: 10px; text-align: right; }}
  #hud-bl {{ bottom: 56px; left: 10px; }}
  .pill {{ display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; margin-left: 6px; }}
  .ok {{ background: #14532d; color: #86efac; }}
  .warn {{ background: #713f12; color: #fde047; }}
  .err {{ background: #7f1d1d; color: #fca5a5; }}
  #bar {{ position: absolute; bottom: 8px; left: 10px; right: 10px; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; justify-content: space-between; pointer-events: auto; }}
  .grp {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; background: rgba(12, 16, 24, 0.78); padding: 5px 8px; border-radius: 8px; border: 1px solid rgba(148,163,184,0.25); }}
  button, select {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 5px 9px; font-size: 12px; font-family: inherit; cursor: pointer; }}
  button:hover, select:hover {{ background: #334155; }}
  button.on {{ background: #0f766e; border-color: #14b8a6; color: #f0fdfa; }}
  button.danger {{ background: #7f1d1d; border-color: #ef4444; }}
  #toast {{ position: absolute; top: 64px; left: 50%; transform: translateX(-50%); background: rgba(15, 118, 110, 0.92); color: #fff; padding: 7px 14px; border-radius: 8px; font-size: 13px; display: none; pointer-events: none; }}
  #touch-pad {{ position: absolute; bottom: 68px; right: 14px; display: none; grid-template-columns: 56px 56px 56px; grid-template-rows: 56px 56px; gap: 6px; pointer-events: auto; }}
  #touch-pad button {{ width: 56px; height: 56px; font-size: 18px; font-weight: 700; opacity: 0.82; border-radius: 10px; }}
  @media (pointer: coarse) {{ #touch-pad {{ display: grid; }} }}
</style>
</head>
<body>
<div id="wrap">
  <canvas id="view" width="1280" height="720"></canvas>
  <div id="hud-tl" class="hud">
    <div id="h-xy">XY  x = +0.00 m   y = +0.00 m   z = +0.00 m</div>
    <div id="h-st">Connecting...</div>
  </div>
  <div id="hud-tr" class="hud">
    <div id="h-rt">RT 1.00x | -- FPS | CAM chase <span id="conn" class="pill warn">WAIT</span></div>
    <div id="h-steer" style="font-size:11px;color:#94a3b8">点击画面锁定鼠标转向 (或按住左键拖拽 / A·D 转向)</div>
  </div>
  <div id="hud-bl" class="hud">
    <div id="h-cmd">cmd v +0.00 m/s   wz +0.00 rad/s</div>
  </div>
  <div id="toast"></div>
  <div id="touch-pad">
    <div></div><button data-hold="w">▲</button><div></div>
    <button data-hold="left">◀</button><button data-hold="s">▼</button><button data-hold="right">▶</button>
  </div>
  <div id="bar">
    <div class="grp">
      <select id="spawn-sel" title="快速传送测试点">{options}</select>
      <button id="btn-tp">传送</button>
      <button id="btn-reset">重生 (R)</button>
      <button id="btn-mark">标记点位 (P)</button>
      <button id="btn-csv">下载记录</button>
    </div>
    <div class="grp">
      <button id="btn-spin">小陀螺 (V)</button>
      <button id="btn-cam">视角 (C)</button>
      <button id="btn-grid" class="on">网格 (G)</button>
      <button id="btn-overlay" class="on">射线 (Tab)</button>
      <button id="btn-col">碰撞体 (B)</button>
      <select id="qual-sel" title="画质与分辨率">
        <option value="720">720p 高清</option>
        <option value="540">540p 极速</option>
      </select>
      <button id="btn-fs">全屏 (F)</button>
    </div>
  </div>
</div>
<script>
const canvas = document.getElementById('view');
const ctx = canvas.getContext('2d', {{ alpha: false }});
const connEl = document.getElementById('conn');
const toastEl = document.getElementById('toast');
let ws = null;
let keys = new Set();
let touchHold = new Set();
let dragging = false;
let lastX = 0;
let pendingDx = 0;
let mouseGain = 0.004;
let decoding = false;
let latestBlob = null;
let rxFrames = 0, rxBytes = 0, rxT0 = performance.now(), rxFps = 0, rxKbps = 0;

function showToast(msg) {{
  toastEl.textContent = msg;
  toastEl.style.display = 'block';
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => {{ toastEl.style.display = 'none'; }}, 2400);
}}

function sendJSON(obj) {{
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}}

function computeInput() {{
  const fwd = ((keys.has('KeyW') || keys.has('ArrowUp') || touchHold.has('w')) ? 1 : 0)
            - ((keys.has('KeyS') || keys.has('ArrowDown') || touchHold.has('s')) ? 1 : 0);
  const ky = ((keys.has('KeyA') || keys.has('ArrowLeft') || touchHold.has('left')) ? 1 : 0)
           - ((keys.has('KeyD') || keys.has('ArrowRight') || touchHold.has('right')) ? 1 : 0);
  const boost = keys.has('ShiftLeft') || keys.has('ShiftRight');
  return {{ type: 'input', fwd, key_yaw: ky, boost }};
}}

function pushInput() {{ sendJSON(computeInput()); }}

async function drawLatest() {{
  if (decoding || !latestBlob) return;
  decoding = true;
  while (latestBlob) {{
    const blob = latestBlob;
    latestBlob = null;
    try {{
      const bmp = await createImageBitmap(blob);
      if (canvas.width !== bmp.width || canvas.height !== bmp.height) {{
        canvas.width = bmp.width;
        canvas.height = bmp.height;
      }}
      ctx.drawImage(bmp, 0, 0);
      bmp.close();
      rxFrames++;
    }} catch (e) {{}}
  }}
  decoding = false;
}}

function connect() {{
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(proto + '//' + location.host + '/ws');
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {{
    connEl.textContent = 'LIVE';
    connEl.className = 'pill ok';
    pushInput();
  }};
  ws.onclose = () => {{
    connEl.textContent = 'RECONN';
    connEl.className = 'pill err';
    setTimeout(connect, 900);
  }};
  ws.onmessage = (ev) => {{
    if (ev.data instanceof ArrayBuffer) {{
      const buf = new Uint8Array(ev.data);
      if (buf.length > 1 && buf[0] === 1) {{
        rxBytes += buf.length;
        latestBlob = new Blob([buf.subarray(1)], {{ type: 'image/jpeg' }});
        drawLatest();
      }}
      return;
    }}
    let m;
    try {{ m = JSON.parse(ev.data); }} catch (e) {{ return; }}
    if (m.type === 'toast') {{ showToast(m.msg); return; }}
    if (m.type !== 'telemetry') return;
    const now = performance.now();
    if (now - rxT0 >= 500) {{
      const dt = (now - rxT0) / 1000;
      rxFps = rxFrames / dt;
      rxKbps = (rxBytes * 8 / 1000) / dt;
      rxFrames = 0; rxBytes = 0; rxT0 = now;
    }}
    document.getElementById('h-xy').textContent =
      (m.collision ? '[COLLISION] ' : '') +
      `XY  x = ${{m.x >= 0 ? '+' : ''}}${{m.x.toFixed(2)}} m   y = ${{m.y >= 0 ? '+' : ''}}${{m.y.toFixed(2)}} m   z = ${{m.z >= 0 ? '+' : ''}}${{m.z.toFixed(2)}} m`;
    document.getElementById('h-st').textContent =
      `${{m.label}}  mode ${{m.mode.padEnd(8)}}  hdg ${{m.heading.toFixed(1)}}°  tilt ${{m.tilt.toFixed(1)}}°  falls ${{m.falls}}  v ${{m.v >= 0 ? '+' : ''}}${{m.v.toFixed(2)}} m/s`;
    document.getElementById('h-rt').innerHTML =
      `RT ${{m.rt.toFixed(2)}}x | ${{rxFps.toFixed(0)}} FPS | ${{(rxKbps/1000).toFixed(1)}} Mbps | CAM ${{m.cam}} ` +
      `<span class="pill ok">LIVE (${{m.clients}})</span>`;
    document.getElementById('h-cmd').textContent =
      `cmd v ${{m.cmd_v >= 0 ? '+' : ''}}${{m.cmd_v.toFixed(2)}} m/s   wz ${{m.cmd_wz >= 0 ? '+' : ''}}${{m.cmd_wz.toFixed(2)}} rad/s   gimbal ${{m.gimbal_tgt.toFixed(0)}}° (act ${{m.gimbal_act.toFixed(0)}}°)`;
    document.getElementById('btn-spin').classList.toggle('on', !!m.spin);
    document.getElementById('btn-grid').classList.toggle('on', !!m.grid);
    document.getElementById('btn-overlay').classList.toggle('on', !!m.overlay);
    document.getElementById('btn-col').classList.toggle('on', !!m.collision);
    document.getElementById('btn-cam').textContent = `视角:${{m.cam}} (C)`;
  }};
}}

// Pointer lock + drag fallback + touch drag
canvas.addEventListener('click', () => {{
  if (document.pointerLockElement !== canvas && canvas.requestPointerLock) {{
    try {{ canvas.requestPointerLock(); }} catch (e) {{}}
  }}
}});
document.addEventListener('pointerlockchange', () => {{
  const locked = document.pointerLockElement === canvas;
  document.getElementById('h-steer').textContent = locked
    ? '鼠标已锁定 (移动鼠标控云台，Esc 释放)'
    : '点击画面锁定鼠标转向 (或按住左键拖拽 / A·D 转向)';
}});
canvas.addEventListener('mousedown', (e) => {{
  if (e.button === 0 && document.pointerLockElement !== canvas) {{
    dragging = true; lastX = e.clientX;
  }}
}});
window.addEventListener('mouseup', () => {{ dragging = false; }});
window.addEventListener('mousemove', (e) => {{
  if (document.pointerLockElement === canvas) {{
    pendingDx += e.movementX;
  }} else if (dragging) {{
    pendingDx += (e.clientX - lastX) * 1.4;
    lastX = e.clientX;
  }}
}});
canvas.addEventListener('touchstart', (e) => {{
  if (e.touches.length === 1) {{ dragging = true; lastX = e.touches[0].clientX; }}
}}, {{ passive: true }});
canvas.addEventListener('touchmove', (e) => {{
  if (dragging && e.touches.length === 1) {{
    pendingDx += (e.touches[0].clientX - lastX) * 1.6;
    lastX = e.touches[0].clientX;
  }}
}}, {{ passive: true }});
canvas.addEventListener('touchend', () => {{ dragging = false; }});
canvas.addEventListener('wheel', (e) => {{
  e.preventDefault();
  sendJSON({{ type: 'wheel', delta: e.deltaY > 0 ? -1 : 1 }});
}}, {{ passive: false }});

setInterval(() => {{
  if (Math.abs(pendingDx) > 0.1) {{
    sendJSON({{ type: 'mouse', dx: pendingDx * mouseGain }});
    pendingDx = 0;
  }}
}}, 16);
setInterval(pushInput, 180);

// Keyboard
const ACTION_KEYS = {{
  KeyV: 'spin', KeyC: 'cam', KeyG: 'grid', Tab: 'overlay',
  KeyB: 'collision', KeyR: 'reset', KeyP: 'mark'
}};
window.addEventListener('keydown', (e) => {{
  if (e.target && (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT')) return;
  if (e.code === 'Tab' || e.code === 'ArrowUp' || e.code === 'ArrowDown' || e.code === 'ArrowLeft' || e.code === 'ArrowRight' || e.code === 'Space') {{
    e.preventDefault();
  }}
  if (e.code === 'KeyF') {{ toggleFs(); return; }}
  if (!e.repeat && ACTION_KEYS[e.code]) {{
    sendJSON({{ type: 'action', name: ACTION_KEYS[e.code] }});
    return;
  }}
  if (!keys.has(e.code)) {{ keys.add(e.code); pushInput(); }}
}});
window.addEventListener('keyup', (e) => {{
  if (keys.delete(e.code)) pushInput();
}});
window.addEventListener('blur', () => {{ keys.clear(); touchHold.clear(); dragging = false; pushInput(); }});
document.addEventListener('visibilitychange', () => {{
  if (document.hidden) {{ keys.clear(); touchHold.clear(); dragging = false; pushInput(); }}
}});

// Buttons
function toggleFs() {{
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
}}
document.getElementById('btn-spin').onclick = () => sendJSON({{ type: 'action', name: 'spin' }});
document.getElementById('btn-cam').onclick = () => sendJSON({{ type: 'action', name: 'cam' }});
document.getElementById('btn-grid').onclick = () => sendJSON({{ type: 'action', name: 'grid' }});
document.getElementById('btn-overlay').onclick = () => sendJSON({{ type: 'action', name: 'overlay' }});
document.getElementById('btn-col').onclick = () => sendJSON({{ type: 'action', name: 'collision' }});
document.getElementById('btn-reset').onclick = () => sendJSON({{ type: 'action', name: 'reset' }});
document.getElementById('btn-mark').onclick = () => sendJSON({{ type: 'action', name: 'mark' }});
document.getElementById('btn-fs').onclick = toggleFs;
document.getElementById('btn-csv').onclick = () => {{ window.open('/events.csv', '_blank'); }};
document.getElementById('btn-tp').onclick = () => {{
  sendJSON({{ type: 'spawn', preset: document.getElementById('spawn-sel').value }});
  document.getElementById('spawn-sel').blur();
}};
document.getElementById('qual-sel').onchange = (e) => {{
  sendJSON({{ type: 'quality', preset: e.target.value }});
  e.target.blur();
}};

// Touch virtual pad
document.querySelectorAll('#touch-pad button[data-hold]').forEach((btn) => {{
  const k = btn.dataset.hold;
  const dn = (e) => {{ e.preventDefault(); touchHold.add(k); pushInput(); }};
  const up = (e) => {{ e.preventDefault(); touchHold.delete(k); pushInput(); }};
  btn.addEventListener('pointerdown', dn);
  btn.addEventListener('pointerup', up);
  btn.addEventListener('pointerleave', up);
  btn.addEventListener('pointercancel', up);
}});

connect();
</script>
</body>
</html>
"""
  return html.encode("utf-8")


class RemoteDriveServer:
  def __init__(self, args):
    self.args = args
    self.html_bytes = _build_html()

    if args.practice_field:
      os.environ.pop("WL_FIELD_DIR", None)
    elif args.field_dir:
      os.environ["WL_FIELD_DIR"] = args.field_dir
    elif not os.environ.get("WL_FIELD_DIR"):
      default_cad = os.path.expanduser("~/rmuc2027_assets/generated")
      if os.path.isfile(os.path.join(default_cad, "collision_manifest.json")):
        os.environ["WL_FIELD_DIR"] = default_cad

    sx, sy = (float(v) for v in args.spawn.split(","))
    self.spawn_xy = [sx, sy]
    self.spawn_heading = math.radians(args.heading)
    os.makedirs(args.out, exist_ok=True)

    from wheelleg import field as F
    from wheelleg.field_driver import field_driver
    from wheelleg import righting as SR
    from wheelleg.unified import Runtime
    from wheelleg.field_view import FieldView
    import wheelleg.viz as viz

    self.F = F
    self.SR = SR
    self.viz = viz

    self.env, self.wenv, self.pol = field_driver(
      args.fast_teacher, args.ckpt, (sx, sy), args.edge_speed,
      manual_respawn=True, continuous_student=args.continuous_student and not args.fast_teacher,
      spawn_heading=self.spawn_heading, perimeter_walls=args.perimeter_walls,
    )
    self.unified = isinstance(self.pol, Runtime)
    self.robot = self.env.scene["robot"]
    self.tw = self.env.command_manager.get_term("twist")
    self.skill = self.env.command_manager.get_term("skill")
    if args.speed is None:
      args.speed = self.tw.cfg.v_max if self.unified else (2.8 if self.tw.cfg.v_max > 3.5 else 2.2)
    self.obs, _ = self.wenv.reset()

    self.handover = SR.Handover()
    self.invalid = False
    self.fails = 0

    self.mjm = self.env.sim.mj_model
    self.mjd = mujoco.MjData(self.mjm)
    self.mjm.vis.global_.offwidth = max(self.mjm.vis.global_.offwidth, args.width, 1280)
    self.mjm.vis.global_.offheight = max(self.mjm.vis.global_.offheight, args.height, 720)
    self.mjm.vis.headlight.ambient[:] = 0.30
    self.mjm.vis.headlight.diffuse[:] = 0.25
    self.mjm.vis.headlight.specular[:] = 0.0
    self.mjm.light_diffuse[:] = 0.5
    self.mjm.light_specular[:] = 0.0

    mujoco.mj_forward(self.mjm, self.mjd)
    self.field_view = FieldView(self.mjm)
    self.opt = mujoco.MjvOption()
    for g in (1, 2, 3, 4, 5):
      self.opt.geomgroup[g] = 0
    self.opt.geomgroup[1] = 1

    self.cam = mujoco.MjvCamera()
    self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    self.cam.trackbodyid = self.mjm.body("robot/base_link").id

    nh, nk, no, nr = F.field_roads.support_grid(F.FIELD_DIR)
    self.grid_segs = _build_grid_segments(nh, nk, no, nr, step=0.5)

    # Probe exact compiled surface z helper for arbitrary preset teleportation
    import copy
    self._ray_m = copy.copy(self.mjm)
    self._ray_m.geom_rgba[self._ray_m.geom_group == 3, 3] = 1.0
    self._ray_d = mujoco.MjData(self._ray_m)
    self._ray_d.qpos[:3] = [-10.0, -2.0, 6.0]
    mujoco.mj_forward(self._ray_m, self._ray_d)
    self._ray_mask = np.eye(6, dtype=np.uint8)[3]
    self._ray_hit = np.zeros(1, dtype=np.int32)
    self._ray_down = np.array([0.0, 0.0, -1.0])

    # Event logger
    self.log_path = os.path.join(args.out, "events.csv")
    new = not os.path.exists(self.log_path)
    self.logf = open(self.log_path, "a", newline="")
    self.logw = csv.writer(self.logf)
    if new:
      self.logw.writerow(["wall_time", "event", "x", "y", "z", "heading_deg", "mode", "tilt_deg", "speed_cmd"])
      self.logf.flush()

    # Shared thread-safe control state
    self.lock = threading.Lock()
    self.ctrl = {
      "fwd": 0,
      "key_yaw": 0,
      "boost": False,
      "mouse_dx": 0.0,
      "last_input_t": 0.0,
      "phi": float(self.robot.data.heading_w[0]),
      "spin": False,
      "grid": True,
      "overlay": not args.no_overlay,
      "collision": args.collision_view,
      "cam": _PRESET_IDX[args.cam_preset],
      "cam_dist": CAM_PRESETS[_PRESET_IDX[args.cam_preset]][1],
      "reset": False,
      "mark": False,
      "teleport": None,
      "quality": "720" if args.height >= 720 else "540",
    }
    self._apply_cam_preset(self.ctrl["cam"])
    self.tw.set_inputs(phi_g=self.ctrl["phi"])
    self.last_snap = self._snapshot()

    # Async broadcast bridge
    self.stop_event = threading.Event()
    self.loop: asyncio.AbstractEventLoop | None = None
    self.clients: dict[object, dict] = {}
    self.latest_telemetry: dict = {}
    self._toasts: list[str] = []

  def _ray_z(self, x: float, y: float) -> float:
    dist = mujoco.mj_ray(self._ray_m, self._ray_d, np.array([x, y, 4.0]), self._ray_down, self._ray_mask, True, -1, self._ray_hit)
    return float(4.0 - dist) if dist >= 0.0 else -0.05

  def _apply_cam_preset(self, idx: int):
    _, dist, elev, fovy = CAM_PRESETS[idx]
    self.cam.distance = dist
    self.cam.elevation = elev
    self.ctrl["cam_dist"] = dist
    self.mjm.vis.global_.fovy = fovy
    if self.field_view.debug_model is not None:
      self.field_view.debug_model.vis.global_.fovy = fovy

  def _current_mode(self) -> str:
    if self.invalid:
      return "INVALID"
    if self.handover.active:
      return "STABILIZE" if self.handover.bracing else ("SELF-RIGHT" if self.unified else "DOWN")
    return ["FOLLOW", "SPIN", "RECOVER"][int(self.tw.mode[0])]

  def _pose(self):
    p = self.robot.data.root_link_pos_w[0].cpu().numpy()
    g = self.robot.data.projected_gravity_b[0].cpu().numpy()
    tilt = math.degrees(math.atan2(float(np.linalg.norm(g[:2])), float(-g[2])))
    return p, math.degrees(float(self.robot.data.heading_w[0])), tilt

  def _snapshot(self):
    p, h, tilt = self._pose()
    return {"p": p.copy(), "h": h, "tilt": tilt, "mode": self._current_mode(), "v": float(self.tw.v_cmd[0])}

  def _log_event(self, name: str, s=None):
    s = s or self._snapshot()
    p = s["p"]
    self.logw.writerow([
      time.strftime("%H:%M:%S"), name,
      f"{p[0]:.2f}", f"{p[1]:.2f}", f"{p[2]:.2f}",
      f"{s['h']:.0f}", s["mode"], f"{s['tilt']:.1f}", f"{s['v']:.2f}",
    ])
    self.logf.flush()
    msg = f"[{name}] x={p[0]:+.2f} y={p[1]:+.2f} z={p[2]:+.2f} hdg={s['h']:.0f}° tilt={s['tilt']:.1f}°"
    print(msg, flush=True)
    return msg

  def _teleport(self, x: float, y: float, yaw_deg: float):
    rad = math.radians(yaw_deg)
    z0 = max(0.24, self._ray_z(x, y) + 0.30)
    self.env._righting_active = False
    self.handover = self.SR.Handover()
    self.invalid = False
    if self.unified:
      self.pol.reset()
    self.obs, _ = self.wenv.reset()
    pose = torch.tensor(
      [[x, y, z0, math.cos(rad / 2.0), 0.0, 0.0, math.sin(rad / 2.0)]],
      dtype=torch.float32, device=self.env.device,
    )
    self.robot.write_root_link_pose_to_sim(pose)
    self.robot.write_root_link_velocity_to_sim(torch.zeros(1, 6, device=self.env.device))
    self.env.sim.forward()
    self.env.sim.sense()
    self.spawn_xy = [x, y]
    self.spawn_heading = rad
    with self.lock:
      self.ctrl["phi"] = rad
      self.ctrl["spin"] = False
      self.ctrl["mouse_dx"] = 0.0
    self.tw.set_inputs(v_cmd=0.0, phi_g=rad, spin=False)
    self.last_snap = self._snapshot()

  def _publish_frame(self, payload: bytes, telemetry: dict | None, toasts: list[str]):
    loop = self.loop
    if loop is None or loop.is_closed():
      return

    def _deliver():
      if telemetry is not None:
        self.latest_telemetry = telemetry
      for slot in list(self.clients.values()):
        slot["frame"] = payload
        if telemetry is not None:
          slot["telemetry"] = telemetry
        if toasts:
          slot["toasts"].extend(toasts)
        slot["ev"].set()

    loop.call_soon_threadsafe(_deliver)

  def sim_render_loop(self):
    """Dedicated physics + EGL render thread (1.00x locked real-time)."""
    cur_res = (self.args.width, self.args.height)
    renderer = mujoco.Renderer(self.mjm, height=cur_res[1], width=cur_res[0], max_geom=40000)
    rgb_buf = np.empty((cur_res[1], cur_res[0], 3), dtype=np.uint8)
    dt = self.env.step_dt
    rt_sync = self.args.time_scale > 0.0
    prev_wall = time.perf_counter()
    sim_accum = dt
    stat_t0 = prev_wall
    stat_sim = 0.0
    rt_disp = self.args.time_scale if rt_sync else 1.0
    last_telem_t = 0.0
    min_frame_dt = 1.0 / max(5.0, float(self.args.stream_fps))
    last_render_t = 0.0
    last_cam_idx = self.ctrl["cam"]
    label = f"{type(self.pol.net).__name__} / perceived" if self.unified else ("FAST TEACHER / oracle" if self.args.fast_teacher else "STUDENT / perceived")

    try:
      while not self.stop_event.is_set():
        # Pause GPU burn cleanly when zero browser clients are connected
        if not self.clients and not self.args.selftest:
          time.sleep(0.05)
          prev_wall = time.perf_counter()
          sim_accum = dt
          continue

        now = time.perf_counter()
        if rt_sync:
          sim_accum = min(sim_accum + min(now - prev_wall, 0.15) * self.args.time_scale, 5.0 * dt)
          prev_wall = now
          if sim_accum < dt:
            time.sleep((dt - sim_accum) / self.args.time_scale)
            now = time.perf_counter()
            sim_accum = min(sim_accum + min(now - prev_wall, 0.15) * self.args.time_scale, 5.0 * dt)
            prev_wall = now
          n_steps = max(1, min(5, int(sim_accum / dt)))
          sim_accum -= n_steps * dt
        else:
          n_steps = 1
          prev_wall = now

        # Snapshot user inputs atomically
        with self.lock:
          stale = (now - self.ctrl["last_input_t"]) > 0.65
          fwd = 0 if stale else int(self.ctrl["fwd"])
          key_yaw = 0 if stale else int(self.ctrl["key_yaw"])
          boost = 1.35 if (not stale and self.ctrl["boost"]) else 1.0
          raw_dx = self.ctrl["mouse_dx"]
          self.ctrl["mouse_dx"] = 0.0
          do_reset = self.ctrl["reset"]
          self.ctrl["reset"] = False
          do_mark = self.ctrl["mark"]
          self.ctrl["mark"] = False
          tp = self.ctrl["teleport"]
          self.ctrl["teleport"] = None
          want_q = self.ctrl["quality"]
          spin = bool(self.ctrl["spin"])
          grid_on = bool(self.ctrl["grid"])
          overlay_on = bool(self.ctrl["overlay"])
          col_on = bool(self.ctrl["collision"])
          cam_idx = int(self.ctrl["cam"])
          cam_dist = float(self.ctrl["cam_dist"])
          phi = float(self.ctrl["phi"])

        # Handle camera preset change & dynamic resolution switch strictly on sim_thread
        if cam_idx != last_cam_idx:
          last_cam_idx = cam_idx
          _, c_dist, c_elev, c_fovy = CAM_PRESETS[cam_idx]
          self.cam.distance = c_dist
          self.cam.elevation = c_elev
          self.mjm.vis.global_.fovy = c_fovy
          if self.field_view.debug_model is not None:
            self.field_view.debug_model.vis.global_.fovy = c_fovy
          with self.lock:
            self.ctrl["cam_dist"] = c_dist
          cam_dist = c_dist

        target_res = (1280, 720) if want_q == "720" else (960, 540)
        if target_res != cur_res:
          renderer.close()
          cur_res = target_res
          renderer = mujoco.Renderer(self.mjm, height=cur_res[1], width=cur_res[0], max_geom=40000)
          rgb_buf = np.empty((cur_res[1], cur_res[0], 3), dtype=np.uint8)

        toasts: list[str] = []
        max_yaw = 8.0 * dt * n_steps
        d_mouse = max(-max_yaw, min(max_yaw, -raw_dx))
        d_mouse_step = d_mouse / n_steps

        if tp is not None:
          tx, ty, th = tp
          self._teleport(tx, ty, th)
          phi = math.radians(th)
          sim_accum = dt
          prev_wall = time.perf_counter()
          toasts.append(f"已传送到 ({tx:+.2f}, {ty:+.2f}), 朝向 {th:.0f}°")
        elif do_reset:
          self._log_event("respawn", self.last_snap)
          self._teleport(self.spawn_xy[0], self.spawn_xy[1], math.degrees(self.spawn_heading))
          phi = self.spawn_heading
          sim_accum = dt
          prev_wall = time.perf_counter()
          toasts.append("已重生到起始点")
        elif not self.invalid:
          with torch.no_grad():
            for _ in range(n_steps):
              phi = math.remainder(phi + key_yaw * 2.8 * dt + d_mouse_step, math.tau)
              up, wc, body, h, v, rate = self.SR.measures(self.env)
              event = self.handover.update(dt, float(up[0]), wc[0].tolist(), bool(body[0]), float(h[0]), float(v[0]), float(rate[0]))
              if event:
                self.fails += int(event == "FALL")
                spin = False
                self._log_event(event)
              self.env._righting_active = (not self.unified) and self.handover.active and (not self.handover.bracing)
              speed = fwd * (min(self.args.speed, 2.8) if self.unified and fwd < 0 else self.args.speed) * boost
              spin &= not self.handover.active
              self.tw.set_inputs(
                v_cmd=0.0 if self.handover.active else speed,
                phi_g=float(self.robot.data.heading_w[0]) if self.handover.bracing else phi,
                spin=spin,
              )
              if self.unified and self.handover.bracing:
                self.tw.set_inputs(sensor_yaw=phi)
              act = self.pol(self.obs)
              self.obs, _, d, _ = self.wenv.step(act.clamp(-1.5, 1.5))
              stat_sim += dt
              self.invalid = bool(d[0])
              if self.invalid:
                self._log_event("PHYSICS_PAUSED", self.last_snap)
                break
              self.last_snap = self._snapshot()
          with self.lock:
            self.ctrl["phi"] = phi
            self.ctrl["spin"] = spin
        else:
          phi = math.remainder(phi + key_yaw * 2.8 * dt * n_steps + d_mouse, math.tau)
          with self.lock:
            self.ctrl["phi"] = phi

        if do_mark:
          toasts.append(self._log_event("mark", self.last_snap))

        # Render + encode JPEG if stream frame interval elapsed
        now_r = time.perf_counter()
        if (now_r - last_render_t) >= min_frame_dt or toasts:
          last_render_t = now_r
          if not self.invalid:
            self.mjd.qpos[:] = self.env.sim.data.qpos[0].cpu().numpy()
          mujoco.mj_forward(self.mjm, self.mjd)
          self.cam.distance = cam_dist
          self.cam.azimuth = math.degrees(phi)
          render_model = self.field_view.collision_model() if col_on else self.mjm
          self.opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = int(col_on)
          mujoco.mjv_updateScene(render_model, self.mjd, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, renderer._scene)
          if grid_on:
            _draw_grid(renderer._scene, self.grid_segs, float(self.mjd.qpos[0]), float(self.mjd.qpos[1]))
          if overlay_on:
            self.viz.draw(renderer._scene, self.env, self.skill, 0)
          rgb = renderer.render(out=rgb_buf)
          jbuf = io.BytesIO()
          jbuf.write(b"\x01")
          Image.fromarray(rgb).save(jbuf, format="JPEG", quality=self.args.jpeg_quality)
          payload = jbuf.getvalue()

          now_end = time.perf_counter()
          if now_end - stat_t0 >= 0.4:
            rt_disp = stat_sim / (now_end - stat_t0)
            stat_t0 = now_end
            stat_sim = 0.0

          telem = None
          if (now_end - last_telem_t) >= 0.04 or toasts:
            last_telem_t = now_end
            p, hdg, tilt = self._pose()
            g_act = hdg
            if self.unified:
              axes = self.mjd.xmat[self.mjm.body("robot/gimbal_yaw").id].reshape(3, 3)
              g_act = math.degrees(math.atan2(axes[1, 0], axes[0, 0])) % 360.0
            telem = {
              "type": "telemetry",
              "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
              "heading": float(hdg), "tilt": float(tilt),
              "v": float(self.robot.data.root_link_lin_vel_b[0, 0]),
              "cmd_v": float(self.tw.vel_command_b[0, 0]),
              "cmd_wz": float(self.tw.vel_command_b[0, 2]),
              "gimbal_tgt": float(math.degrees(phi) % 360.0),
              "gimbal_act": float(g_act),
              "mode": self._current_mode(),
              "label": label,
              "falls": int(self.fails),
              "rt": float(rt_disp),
              "cam": CAM_PRESETS[cam_idx][0],
              "spin": spin, "grid": grid_on, "overlay": overlay_on, "collision": col_on,
              "clients": len(self.clients),
            }
          self._publish_frame(payload, telem, toasts)
    finally:
      renderer.close()

  def process_http(self, connection, request):
    path = request.path.split("?", 1)[0]
    if path == "/ws":
      return None
    if path in ("/", "/index.html"):
      return Response(200, "OK", Headers([
        ("Content-Type", "text/html; charset=utf-8"),
        ("Cache-Control", "no-store"),
      ]), self.html_bytes)
    if path == "/health":
      body = json.dumps({"ok": True, "clients": len(self.clients), "telemetry": self.latest_telemetry}).encode("utf-8")
      return Response(200, "OK", Headers([("Content-Type", "application/json")]), body)
    if path == "/events.csv":
      data = Path(self.log_path).read_bytes() if os.path.isfile(self.log_path) else b""
      return Response(200, "OK", Headers([
        ("Content-Type", "text/csv; charset=utf-8"),
        ("Content-Disposition", "attachment; filename=rmuc_events.csv"),
      ]), data)
    return Response(404, "Not Found", Headers([("Content-Type", "text/plain")]), b"Not Found")

  async def ws_handler(self, websocket):
    slot = {"frame": None, "telemetry": None, "toasts": [], "ev": asyncio.Event()}
    self.clients[websocket] = slot
    peer = getattr(websocket, "remote_address", ("?", 0))
    print(f"[web] client connected: {peer} (total={len(self.clients)})", flush=True)

    async def sender():
      while True:
        await slot["ev"].wait()
        slot["ev"].clear()
        frame = slot["frame"]
        slot["frame"] = None
        telem = slot["telemetry"]
        slot["telemetry"] = None
        toasts = slot["toasts"]
        if toasts:
          slot["toasts"] = []
        if frame is not None:
          await websocket.send(frame)
        if telem is not None:
          await websocket.send(json.dumps(telem))
        for msg in toasts:
          await websocket.send(json.dumps({"type": "toast", "msg": msg}))

    send_task = asyncio.create_task(sender())
    try:
      async for raw in websocket:
        if not isinstance(raw, str):
          continue
        try:
          msg = json.loads(raw)
        except Exception:
          continue
        mtype = msg.get("type")
        with self.lock:
          if mtype == "input":
            self.ctrl["fwd"] = max(-1, min(1, int(msg.get("fwd", 0))))
            self.ctrl["key_yaw"] = max(-1, min(1, int(msg.get("key_yaw", 0))))
            self.ctrl["boost"] = bool(msg.get("boost", False))
            self.ctrl["last_input_t"] = time.perf_counter()
          elif mtype == "mouse":
            dx = float(msg.get("dx", 0.0))
            if math.isfinite(dx):
              self.ctrl["mouse_dx"] += max(-0.8, min(0.8, dx))
              self.ctrl["last_input_t"] = time.perf_counter()
          elif mtype == "wheel":
            delta = float(msg.get("delta", 0.0))
            self.ctrl["cam_dist"] = float(np.clip(self.ctrl["cam_dist"] - 0.25 * delta, 1.2, 6.0))
          elif mtype == "action":
            act = msg.get("name")
            if act == "spin":
              self.ctrl["spin"] = not self.ctrl["spin"]
            elif act == "grid":
              self.ctrl["grid"] = not self.ctrl["grid"]
            elif act == "overlay":
              self.ctrl["overlay"] = not self.ctrl["overlay"]
            elif act == "collision":
              self.ctrl["collision"] = not self.ctrl["collision"]
            elif act == "cam":
              self.ctrl["cam"] = (self.ctrl["cam"] + 1) % len(CAM_PRESETS)
            elif act == "reset":
              self.ctrl["reset"] = True
            elif act == "mark":
              self.ctrl["mark"] = True
          elif mtype == "spawn":
            preset = msg.get("preset")
            if preset in _SPAWN_MAP:
              self.ctrl["teleport"] = _SPAWN_MAP[preset]
          elif mtype == "quality":
            q = str(msg.get("preset", "720"))
            if q in ("720", "540"):
              self.ctrl["quality"] = q
    except Exception:
      pass
    finally:
      send_task.cancel()
      self.clients.pop(websocket, None)
      with self.lock:
        if not self.clients:
          self.ctrl["fwd"] = 0
          self.ctrl["key_yaw"] = 0
          self.ctrl["boost"] = False
      print(f"[web] client disconnected: {peer} (total={len(self.clients)})", flush=True)

  def close(self):
    self.stop_event.set()
    self.wenv.close()
    self.logf.close()


async def _run_server(srv: RemoteDriveServer, host: str, port: int, selftest: bool):
  srv.loop = asyncio.get_running_loop()
  sim_thread = threading.Thread(target=srv.sim_render_loop, name="sim-render", daemon=True)
  sim_thread.start()
  try:
    async with serve(
      srv.ws_handler, host, port,
      process_request=srv.process_http,
      max_size=2**20,
      ping_interval=10,
      ping_timeout=10,
    ):
      ips = _detect_lan_ips()
      print(f"RMUC2027 LAN Remote Drive listening on {host}:{port}", flush=True)
      for ip in ips:
        print(f"  -> Open in browser: http://{ip}:{port}/", flush=True)
      if selftest:
        import urllib.request
        from websockets.asyncio.client import connect as ws_connect
        # 1. Verify HTTP GET / without blocking the event loop or hitting any system proxy
        def _fetch_root():
          opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
          with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            return resp.status, resp.read()
        status, html = await asyncio.to_thread(_fetch_root)
        assert status == 200 and b"RMUC2027 LAN Remote Drive" in html
        # 2. Verify WebSocket frame + telemetry + forward drive input
        async with ws_connect(f"ws://127.0.0.1:{port}/ws", max_size=2**22, proxy=None) as ws:
          await ws.send(json.dumps({"type": "input", "fwd": 1, "key_yaw": 0, "boost": False}))
          got_jpeg = 0
          got_telem = None
          t0 = time.perf_counter()
          while time.perf_counter() - t0 < 4.0 and (got_jpeg < 8 or got_telem is None):
            msg = await asyncio.wait_for(ws.recv(), timeout=3.0)
            if isinstance(msg, bytes) and len(msg) > 1000 and msg[0] == 1:
              got_jpeg += 1
              if got_jpeg == 3:
                Path(srv.args.out, "selftest_frame.jpg").write_bytes(msg[1:])
            elif isinstance(msg, str):
              obj = json.loads(msg)
              if obj.get("type") == "telemetry":
                got_telem = obj
          await ws.send(json.dumps({"type": "action", "name": "mark"}))
          await asyncio.sleep(0.15)
        assert got_jpeg >= 5 and got_telem is not None, f"selftest failed: jpeg={got_jpeg}, telem={got_telem}"
        print(f"[selftest PASS] received {got_jpeg} JPEG frames, RT={got_telem['rt']:.2f}x, xy=({got_telem['x']:+.2f},{got_telem['y']:+.2f})", flush=True)
        return
      await asyncio.Future()
  finally:
    srv.stop_event.set()
    sim_thread.join(timeout=3.0)
    srv.close()


def main():
  default_ckpt = "checkpoints/policy.pt"

  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--host", default="0.0.0.0", help="bind address (0.0.0.0 for LAN)")
  ap.add_argument("--port", type=int, default=8765, help="HTTP + WebSocket port")
  ap.add_argument("--ckpt", default=default_ckpt)
  ap.add_argument("--fast-teacher", action="store_true")
  ap.add_argument("--continuous-student", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--spawn", default="-6.20,-2.45")
  ap.add_argument("--heading", type=float, default=0.0)
  ap.add_argument("--out", default="runs/drive_web")
  ap.add_argument("--speed", type=float, default=None)
  ap.add_argument("--edge-speed", type=float, default=2.6)
  ap.add_argument("--width", type=int, default=1280)
  ap.add_argument("--height", type=int, default=720)
  ap.add_argument("--jpeg-quality", type=int, default=78)
  ap.add_argument("--stream-fps", type=float, default=50.0)
  ap.add_argument("--time-scale", type=float, default=1.0)
  ap.add_argument("--cam-preset", choices=("chase", "wide", "close"), default="chase")
  ap.add_argument("--no-overlay", action="store_true")
  ap.add_argument("--collision-view", action="store_true")
  ap.add_argument("--field-dir", default=None)
  ap.add_argument("--practice-field", action="store_true")
  ap.add_argument("--perimeter-walls", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--selftest", action="store_true", help="start, verify HTTP+WS JPEG+input locally, exit")
  args = ap.parse_args()

  srv = RemoteDriveServer(args)
  asyncio.run(_run_server(srv, args.host, args.port, args.selftest))


if __name__ == "__main__":
  main()
