"""Drive the robot on the RMUC2027 field with keyboard + mouse and read its map position.

  mouse (move)   gimbal yaw target in the world (horizontal mouse motion turns it); left/right arrows also steer
  W / S or ↑ / ↓ forward / backward (hold)
  V              toggle spin mode (gimbal keeps pointing the same way, chassis spins)
  Shift          boost speed (x1.35)         R   respawn at the start point
  P              print the current XY to the terminal and log it
  Esc            free the mouse; Esc again (or closing the window) quits
  Tab            toggle the perception overlay (rays, ToF, perceived map)
  G              toggle the 1 m ground grid
  C / scroll     cycle chase/wide/close camera preset / zoom distance
  B              switch between the CAD view and actual field collision hulls
  M              release / capture the mouse (released: normal cursor, no gimbal steering)
  F11            fullscreen on / off (or start with --fullscreen)

The window shows the robot XY (field coordinates, metres), heading, mode, speed and tilt. Whenever the
robot falls (episode termination) or you press P, a line with the XY is appended to
<out>/events.csv, so a failure can be reported as "x, y" and replayed with --spawn x,y.

usage: python drive_field.py [--ckpt checkpoints/policy.pt] [--spawn -9.78,-2.83] [--out runs/drive]
"""
import argparse
import csv
import math
import os
import time

os.environ.setdefault("MUJOCO_GL", "glfw")
import glfw
import mujoco
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/policy.pt")
ap.add_argument("--fast-teacher", action="store_true", help="new continuous-hip teacher with oracle terrain triggers")
ap.add_argument('--righting-actor', help='self-righting JIT actor (default: local checkpoints/self_righting_actor.pt)')
ap.add_argument('--hurdle-actor',help='perception-triggered over-the-beam specialist JIT')
ap.add_argument('--heading',type=float,default=-89.,help='spawn heading in degrees; west = 180')
ap.add_argument('--continuous-student',action=argparse.BooleanOptionalAction,default=True,
                help='use continuous hips + periodic targets/observations for the student (default); disable for legacy comparisons')
ap.add_argument("--spawn", default="-9.78,-2.83")
ap.add_argument("--out", default="runs/drive")
ap.add_argument("--speed", type=float, help="W/S speed before Shift boost; default 3.6 for unified policies, 2.2 otherwise")
ap.add_argument("--mouse-gain", type=float, default=0.004, help="rad of gimbal yaw per mouse pixel")
ap.add_argument('--raw-mouse',action='store_true',help='opt in to raw mouse motion for a local physical mouse')
ap.add_argument("--width", type=int, default=1440)
ap.add_argument("--height", type=int, default=900)
ap.add_argument("--no-overlay", action="store_true")
ap.add_argument('--collision-view',action='store_true',help='start with the field collision hulls displayed; B toggles')
ap.add_argument("--fullscreen", action="store_true", help="start fullscreen (F11 toggles)")
ap.add_argument("--edge-speed", type=float, default=2.6, help="drop-off assist speed in m/s (0 = off)")
ap.add_argument("--field-dir", help="full CAD RMUC2027 generated directory (auto-detects ~/rmuc2027_assets/generated)")
ap.add_argument("--practice-field", action="store_true", help="force simplified procedural practice field instead of full CAD")
ap.add_argument("--perimeter-walls", action=argparse.BooleanOptionalAction, default=True,
                help="enclose the 28m x 16m RMUC arena with solid perimeter walls (default: enabled)")
ap.add_argument("--time-scale", type=float, default=1.0,
                help="real-time physics speed multiplier with catch-up (default: 1.0 = locked 1.00x real time; 0 = 1 step/frame)")
ap.add_argument("--cam-preset", choices=("chase", "wide", "close"), default="chase",
                help="camera preset (C cycles chase/wide/close, scroll wheel zooms)")
ap.add_argument("--selftest", type=int, default=0, help="run N scripted frames, save a screenshot, exit")
args = ap.parse_args()
if args.practice_field:
  os.environ.pop("WL_FIELD_DIR", None)
elif args.field_dir:
  os.environ["WL_FIELD_DIR"] = args.field_dir
elif not os.environ.get("WL_FIELD_DIR"):
  _default_cad = os.path.expanduser("~/rmuc2027_assets/generated")
  if os.path.isfile(os.path.join(_default_cad, "collision_manifest.json")):
    os.environ["WL_FIELD_DIR"] = _default_cad
sx, sy = (float(v) for v in args.spawn.split(","))
os.makedirs(args.out, exist_ok=True)
from wheelleg import field as F
from wheelleg.field_driver import field_driver

from wheelleg import righting as SR
env, wenv, pol = field_driver(
  False, args.ckpt, (sx, sy), args.edge_speed,
  manual_respawn=True, continuous_student=True,
  spawn_heading=math.radians(args.heading), perimeter_walls=args.perimeter_walls,
)
from wheelleg.unified import Runtime
unified = isinstance(pol, Runtime)
right_actor = None
hurdle = None
if unified:
  print(f'AME-2 perception policy: {args.ckpt}', flush=True)
handover=SR.Handover(); invalid=False

def current_mode():
  if invalid: return 'INVALID: R'
  if handover.active: return 'STABILIZE' if handover.bracing else ('SELF-RIGHT' if unified or right_actor is not None else 'DOWN: R')
  if hurdle is not None and hurdle.active:return 'HURDLE'
  return ['FOLLOW','SPIN','RECOVER'][int(tw.mode[0])]
robot = env.scene["robot"]
tw = env.command_manager.get_term("twist")
if args.speed is None:
  args.speed = tw.cfg.v_max if unified else (2.8 if tw.cfg.v_max > 3.5 else 2.2)
skill = env.command_manager.get_term("skill")
obs, _ = wenv.reset()

# ---- window / renderer -------------------------------------------------------------------
mjm = env.sim.mj_model
mjd = mujoco.MjData(mjm)
if not glfw.init():
  raise SystemExit('Interactive driving requires a graphical session. For headless testing, run bash scripts/reproduce.sh.')
if args.selftest:
  glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
_mode = glfw.get_video_mode(glfw.get_primary_monitor())
# the offscreen buffer must cover the largest framebuffer (fullscreen)
mjm.vis.global_.offwidth = max(mjm.vis.global_.offwidth, args.width, _mode.size.width)
mjm.vis.global_.offheight = max(mjm.vis.global_.offheight, args.height, _mode.size.height)
win = glfw.create_window(args.width, args.height,
  "RMUC2027 drive - fast teacher 3.5 m/s" if args.fast_teacher else "RMUC2027 drive", None, None)
glfw.make_context_current(win)
glfw.swap_interval(0)
_windowed = {"pos": glfw.get_window_pos(win), "size": (args.width, args.height)}
from wheelleg.drive_yaw import MouseYaw
mouse_yaw=MouseYaw(args.mouse_gain)


def set_fullscreen(on):
  if on == bool(glfw.get_window_monitor(win)):
    return
  mouse_yaw.reset()
  if on:
    _windowed["pos"] = glfw.get_window_pos(win)
    _windowed["size"] = glfw.get_window_size(win)
    mon = glfw.get_primary_monitor()
    vm = glfw.get_video_mode(mon)
    glfw.set_window_monitor(win, mon, 0, 0, vm.size.width, vm.size.height, vm.refresh_rate)
  else:
    glfw.set_window_monitor(win, None, _windowed["pos"][0], _windowed["pos"][1], *_windowed["size"], 0)
  glfw.swap_interval(0)


def set_capture(on):
  """Mouse captured = hidden cursor steering the gimbal; released = normal cursor, no steering."""
  state["capture"] = on
  mouse_yaw.reset()
  glfw.set_input_mode(win, glfw.CURSOR, glfw.CURSOR_DISABLED if on else glfw.CURSOR_NORMAL)
  # Remote desktops may supply normal motion but no raw physical-device events.
  if args.raw_mouse and glfw.raw_mouse_motion_supported():glfw.set_input_mode(win,glfw.RAW_MOUSE_MOTION,glfw.TRUE if on else glfw.FALSE)

CAM_PRESETS = (
  ("chase", 2.35, -17.0, 56.0),
  ("wide",  3.30, -22.0, 48.0),
  ("close", 1.65, -13.0, 64.0),
)
_PRESET_IDX = {p[0]: i for i, p in enumerate(CAM_PRESETS)}

scn = mujoco.MjvScene(mjm, maxgeom=40000)
opt = mujoco.MjvOption()
ctx = mujoco.MjrContext(mjm, mujoco.mjtFontScale.mjFONTSCALE_100)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = mjm.body("robot/base_link").id
for g in (1, 2, 3, 4, 5):
  opt.geomgroup[g] = 0           # draw only group 0 (field visual meshes + robot); hull collision stays hidden
opt.geomgroup[1] = 1             # visual-only robot parts (turret split)
import wheelleg.viz as viz
from wheelleg.field_view import FieldView
mujoco.mj_forward(mjm, mjd)
field_view = FieldView(mjm)


def apply_cam_preset(idx):
  _, dist, elev, fovy = CAM_PRESETS[idx]
  cam.distance = dist
  cam.elevation = elev
  mjm.vis.global_.fovy = fovy
  if field_view.debug_model is not None:
    field_view.debug_model.vis.global_.fovy = fovy


# display only: the default light set (headlight + scene light) washes the grey floor out to white
mjm.vis.headlight.ambient[:] = 0.30
mjm.vis.headlight.diffuse[:] = 0.25
mjm.vis.headlight.specular[:] = 0.0
mjm.light_diffuse[:] = 0.5
mjm.light_specular[:] = 0.0

# ---- 1 m ground grid (display only): precomputed & collinear-merged once at startup ----------
_NH, _NK, _NO, _NR = F.field_roads.support_grid(F.FIELD_DIR)


def _surface(x, y):
  j = np.clip(((x - _NO[0]) / _NR).astype(int), 0, _NH.shape[1] - 1)
  i = np.clip(((y - _NO[1]) / _NR).astype(int), 0, _NH.shape[0] - 1)
  return np.where(_NK[i, j], _NH[i, j], np.nan)


def _build_grid_segments(step=0.5):
  x_lo = int(math.floor(_NO[0]))
  x_hi = int(math.ceil(_NO[0] + _NH.shape[1] * _NR))
  y_lo = int(math.floor(_NO[1]))
  y_hi = int(math.ceil(_NO[1] + _NH.shape[0] * _NR))
  segs = []
  for axis in (0, 1):
    k_lo, k_hi = (x_lo, x_hi) if axis == 0 else (y_lo, y_hi)
    t_lo, t_hi = (y_lo, y_hi) if axis == 0 else (x_lo, x_hi)
    ts = np.arange(t_lo, t_hi + 1e-6, step)
    for k in range(k_lo, k_hi + 1):
      xs = np.full_like(ts, float(k)) if axis == 0 else ts
      ys = ts if axis == 0 else np.full_like(ts, float(k))
      z = _surface(xs, ys) + 0.012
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


_GRID_SEGS = _build_grid_segments(step=0.5)
_GRID_ZERO = np.zeros(3, dtype=np.float64)
_GRID_EYE = np.eye(3, dtype=np.float64).flatten()
_GRID_RGBA = np.array((0.78, 0.82, 0.88, 0.45), dtype=np.float32)


def draw_grid(scn, cx, cy, half=7.0):
  x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half
  line_t = mujoco.mjtGeom.mjGEOM_LINE
  for p0, p1, lx0, lx1, ly0, ly1 in _GRID_SEGS:
    if lx1 < x0 or lx0 > x1 or ly1 < y0 or ly0 > y1:
      continue
    if scn.ngeom >= scn.maxgeom:
      break
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, line_t, _GRID_ZERO, _GRID_ZERO, _GRID_EYE, _GRID_RGBA)
    mujoco.mjv_connector(g, line_t, 1.0, p0, p1)
    scn.ngeom += 1


# ---- input state -------------------------------------------------------------------------
state = {"phi": float(robot.data.heading_w[0]), "spin": False, "grid": True, "capture": True, "overlay": not args.no_overlay,
         "events": [], "collision": args.collision_view, "cam": _PRESET_IDX[args.cam_preset]}
apply_cam_preset(state["cam"])


def on_cursor(w, x, y):
  mouse_yaw.sample(x,state['capture'] and glfw.get_window_attrib(w,glfw.FOCUSED),glfw.get_window_size(w)[0])


def on_click(w,button,action,mods):
  if button==glfw.MOUSE_BUTTON_LEFT and action==glfw.PRESS and not state['capture']:
    set_capture(True)


def on_scroll(w, xoff, yoff):
  cam.distance = float(np.clip(cam.distance - 0.25 * yoff, 1.2, 6.0))


def on_key(w, key, sc, action, mods):
  if action != glfw.PRESS:
    return
  if key == glfw.KEY_V:
    state["spin"] = not state["spin"]
  elif key == glfw.KEY_TAB:
    state["overlay"] = not state["overlay"]
  elif key == glfw.KEY_G:
    state["grid"] = not state["grid"]
  elif key == glfw.KEY_C:
    state["cam"] = (state["cam"] + 1) % len(CAM_PRESETS)
    apply_cam_preset(state["cam"])
  elif key == glfw.KEY_B:
    state['collision'] = not state['collision']
  elif key == glfw.KEY_R:
    state["reset"] = True
  elif key == glfw.KEY_P:
    state["mark"] = True
  elif key == glfw.KEY_M:
    set_capture(not state["capture"])
  elif key == glfw.KEY_F11:
    set_fullscreen(not glfw.get_window_monitor(w))
  elif key == glfw.KEY_ESCAPE:
    if state["capture"]:
      set_capture(False)            # first Esc only frees the mouse
    else:
      glfw.set_window_should_close(w, True)


glfw.set_cursor_pos_callback(win, on_cursor)
glfw.set_mouse_button_callback(win,on_click)
glfw.set_scroll_callback(win, on_scroll)
glfw.set_window_focus_callback(win,lambda *_:mouse_yaw.reset())
glfw.set_window_size_callback(win,lambda *_:mouse_yaw.reset())
glfw.set_key_callback(win, on_key)
set_capture(not args.selftest)     # scripted runs leave the desktop cursor alone
if args.fullscreen and not args.selftest:
  set_fullscreen(True)

log_path = os.path.join(args.out, "events.csv")
new = not os.path.exists(log_path)
logf = open(log_path, "a", newline="")
logw = csv.writer(logf)
if new:
  logw.writerow(["wall_time", "event", "x", "y", "z", "heading_deg", "mode", "tilt_deg", "speed_cmd"])


def pose():
  p = robot.data.root_link_pos_w[0].cpu().numpy()
  g = robot.data.projected_gravity_b[0].cpu().numpy()
  tilt = math.degrees(math.atan2(float(np.linalg.norm(g[:2])), float(-g[2])))
  return p, math.degrees(float(robot.data.heading_w[0])), tilt


def snapshot():
  p, h, tilt = pose()
  return {"p": p.copy(), "h": h, "tilt": tilt, "mode": current_mode(), "v": float(tw.v_cmd[0])}


def log_event(name, s=None):
  s = s or snapshot()
  p = s["p"]
  logw.writerow([time.strftime("%H:%M:%S"), name, f"{p[0]:.2f}", f"{p[1]:.2f}", f"{p[2]:.2f}", f"{s['h']:.0f}", s["mode"], f"{s['tilt']:.1f}", f"{s['v']:.2f}"])
  logf.flush()
  print(f"[{name}] x={p[0]:+.2f} y={p[1]:+.2f} z={p[2]:+.2f} heading={s['h']:.0f} deg mode={s['mode']} tilt={s['tilt']:.1f}", flush=True)


tw.set_inputs(phi_g=state["phi"])
last = snapshot()
dt = env.step_dt
rt_sync = (not args.selftest) and (args.time_scale > 0.0)
prev_wall = time.perf_counter()
sim_accum = dt
stat_t0 = prev_wall
stat_sim = 0.0
stat_frames = 0
rt_disp = args.time_scale if rt_sync else 1.0
fps_disp = 1.0 / dt
fails = 0
print(f"drive: spawn ({sx}, {sy}); W/S drive, mouse = gimbal yaw, V = spin, C/scroll = cam, P = mark XY, R = respawn, Esc = quit", flush=True)
while not glfw.window_should_close(win):
  now_wall = time.perf_counter()
  if rt_sync:
    sim_accum = min(sim_accum + min(now_wall - prev_wall, 0.15) * args.time_scale, 5.0 * dt)
    prev_wall = now_wall
    if sim_accum < dt:
      time.sleep((dt - sim_accum) / args.time_scale)
      now_wall = time.perf_counter()
      sim_accum = min(sim_accum + min(now_wall - prev_wall, 0.15) * args.time_scale, 5.0 * dt)
      prev_wall = now_wall
    n_steps = max(1, min(5, int(sim_accum / dt)))
    sim_accum -= n_steps * dt
  else:
    n_steps = 1
    prev_wall = now_wall

  glfw.poll_events()
  focused=bool(glfw.get_window_attrib(win,glfw.FOCUSED))
  key_yaw=((glfw.get_key(win,glfw.KEY_LEFT)==glfw.PRESS)-(glfw.get_key(win,glfw.KEY_RIGHT)==glfw.PRESS)) if focused else 0
  d_mouse=math.remainder(mouse_yaw.advance(0.0,dt*n_steps),math.tau)
  d_mouse_step=d_mouse/n_steps
  held=lambda k:focused and glfw.get_key(win,k)==glfw.PRESS
  forward=held(glfw.KEY_W) or held(glfw.KEY_UP)
  backward=held(glfw.KEY_S) or held(glfw.KEY_DOWN)
  fwd=int(forward)-int(backward)
  if args.selftest:
    frame = state.setdefault("frame", 0)
    state["frame"] = frame + 1
    fwd = 1 if 25 <= frame < args.selftest - 100 else 0
    state["spin"] = not args.fast_teacher and args.selftest - 100 <= frame
  boost = 1.35 if glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS else 1.0
  keys_down = [n for n, k in (("W", glfw.KEY_W), ("S", glfw.KEY_S), ("Up",glfw.KEY_UP), ("Down",glfw.KEY_DOWN), ("Shift", glfw.KEY_LEFT_SHIFT)) if held(k)]
  if args.selftest:
    keys_down = (["W"] if fwd > 0 else []) + (["S"] if fwd < 0 else [])
  if state["spin"]:
    keys_down.append("V(spin on)")
  if state.pop('reset',False):
    log_event('respawn',last)
    env._righting_active=False; handover=SR.Handover(); invalid=False
    if hurdle is not None:hurdle.reset()
    if unified:pol.reset()
    mouse_yaw.reset()
    obs,_=wenv.reset()
    state["phi"] = float(robot.data.heading_w[0])
    state["spin"] = False
    tw.set_inputs(v_cmd=0.,phi_g=state['phi'],spin=False)
    last=snapshot()
    sim_accum = dt
    prev_wall = time.perf_counter()
  elif not invalid:
    with torch.no_grad():
      for _ in range(n_steps):
        state['phi']=math.remainder(state['phi']+key_yaw*2.8*dt+d_mouse_step,math.tau)
        up,wc,body,h,v,rate=SR.measures(env)
        event=handover.update(dt,float(up[0]),wc[0].tolist(),bool(body[0]),float(h[0]),float(v[0]),float(rate[0]))
        if event:
          fails+=int(event=='FALL'); state['spin']=False
          log_event(event)
        env._righting_active=not unified and handover.active and not handover.bracing
        speed=fwd*(min(args.speed,2.8) if unified and fwd<0 else args.speed)*boost
        ha=None
        if hurdle is not None:
          ha,he=hurdle.step(speed,not handover.active and not state['spin'] and int(tw.mode[0])==0 and fwd>=0)
          if he:log_event(he)
        state['spin'] &= not handover.active
        tw.set_inputs(v_cmd=0. if handover.active else speed,phi_g=float(robot.data.heading_w[0]) if handover.bracing else state['phi'],spin=state['spin'])
        if unified and handover.bracing:tw.set_inputs(sensor_yaw=state['phi'])
        if env._righting_active:
          act=right_actor(SR.right_obs(env)) if right_actor is not None and handover.recenter<=0. else torch.zeros((1,6),device=env.device)
        elif ha is not None:
          env._righting_active=True  # native continuous-hip specialist action units
          act=ha
        else:
          act=pol(obs)
        obs,_,d,_=wenv.step(act.clamp(-1.5,1.5))
        stat_sim += dt
        invalid=bool(d[0])
        if invalid:
          log_event('PHYSICS_PAUSED',last)
          break
        last=snapshot()
  else:
    state['phi']=math.remainder(state['phi']+key_yaw*2.8*dt*n_steps+d_mouse,math.tau)
  if state.pop('mark',False): log_event('mark',last)
  # ---- draw ----
  if not invalid: mjd.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
  mujoco.mj_forward(mjm, mjd)
  cam.azimuth = math.degrees(state["phi"])             # camera behind the gimbal, looking along its heading
  render_model = field_view.collision_model() if state['collision'] else mjm
  opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = int(state['collision'])
  mujoco.mjv_updateScene(render_model, mjd, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
  if state["grid"]:
    draw_grid(scn, float(mjd.qpos[0]), float(mjd.qpos[1]))
  if state["overlay"]:
    viz.draw(scn, env, skill, 0)
  vp = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(win))
  mujoco.mjr_render(vp, scn, ctx)
  p, h, tilt = pose()
  mode = current_mode()
  cam_name = CAM_PRESETS[state["cam"]][0]
  txt1 = ('[COLLISION] ' if state['collision'] else '') + f"XY  x = {p[0]:+7.2f} m   y = {p[1]:+7.2f} m   z = {p[2]:+5.2f} m"
  speed_actual = float(robot.data.root_link_lin_vel_b[0, 0])
  label = f'{type(pol.net).__name__} / perceived' if unified else ("FAST TEACHER / oracle" if args.fast_teacher else "STUDENT / perceived")
  txt2 = f"{label}  mode {mode:8s}  hdg {h:6.1f} deg  tilt {tilt:4.1f} deg  falls {fails}  v {speed_actual:+.2f} m/s"
  txt_tr = f"RT {rt_disp:4.2f}x  {fps_disp:4.0f} FPS  CAM {cam_name}"
  txt3 = 'W/S drive  mouse yaw  V spin  C/wheel cam\nG grid  Tab rays  P mark  R reset  M mouse' + (' [ON]' if state['capture'] else ' [FREE]')
  mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp, txt1 + "\n" + txt2, "", ctx)
  mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPRIGHT, vp, txt_tr, "", ctx)
  mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT, vp, txt3, "", ctx)
  txt4 = f"keys: {' + '.join(keys_down) if keys_down else '-'}"
  if args.selftest:txt4+='   SCRIPTED TEST'
  elif not focused:txt4+='   CLICK WINDOW FOR KEYBOARD'
  elif invalid:txt4+='   SIM PAUSED: press R'
  elif handover.active:txt4+='   DRIVE LOCKED: self-righting (R to respawn)'
  elif forward and backward:txt4+='   FORWARD + REVERSE: zero command'
  if hurdle is not None and hurdle.too_close: txt4 += '   HURDLE: too close for takeoff'
  txt5 = f"cmd v {float(tw.vel_command_b[0, 0]):+.2f} m/s   wz {float(tw.vel_command_b[0, 2]):+.2f} rad/s   gimbal target {math.degrees(state['phi']) % 360:5.0f} deg"
  if unified and fwd>0 and current_mode()=='FOLLOW' and hasattr(pol,'speed'):txt5+=f'   AUTO {float(pol.speed[0]):.2f} m/s'
  if unified:
    axes=mjd.xmat[mjm.body('robot/gimbal_yaw').id].reshape(3,3)
    txt5+=f'   actual {math.degrees(math.atan2(axes[1,0],axes[0,0]))%360:5.0f} deg'
  mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, vp, txt4 + "\n" + txt5, "", ctx)
  if args.selftest and state["frame"] == args.selftest:
    buf = np.zeros((vp.height, vp.width, 3), dtype=np.uint8)
    mujoco.mjr_readPixels(buf, None, vp, ctx)
    import imageio.v2 as iio
    iio.imwrite(os.path.join(args.out, "selftest.png"), np.flipud(buf))
    log_event("mark")
    break
  glfw.swap_buffers(win)
  stat_frames += 1
  now_end = time.perf_counter()
  if now_end - stat_t0 >= 0.35:
    t_el = now_end - stat_t0
    rt_disp = stat_sim / t_el
    fps_disp = stat_frames / t_el
    stat_t0 = now_end
    stat_sim = 0.0
    stat_frames = 0
glfw.terminate()
logf.close()
