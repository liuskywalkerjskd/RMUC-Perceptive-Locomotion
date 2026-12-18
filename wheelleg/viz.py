"""Perception overlay for MuJoCo offscreen renders (eval videos).

Draws, for one env, into an already-updated mjvScene:
  * Mid-360 rays (a subset, thin green lines) and all current returns (green dots)
  * front ToF returns (orange dots)
  * the perceived elevation map (known cells as flat tiles; colour = height relative to the
    estimated ground: blue below, green level, red above)
  * the exact forward scan returns (small white dots) when no perceived map exists
  * a jump-phase indicator above the robot (grey idle, yellow crouch, red push, magenta
    flight, cyan land)
"""
import mujoco
import numpy as np

PHASE_RGBA = [
  (0.6, 0.6, 0.6, 0.9), (1.0, 0.85, 0.1, 1.0), (1.0, 0.15, 0.1, 1.0),
  (0.9, 0.2, 0.9, 1.0), (0.1, 0.9, 0.9, 1.0),
]
_EYE = np.eye(3).flatten()


def _add(scn, gtype, size, pos, rgba, mat=_EYE):
  if scn.ngeom >= scn.maxgeom:
    return None
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(g, gtype, np.asarray(size, dtype=np.float64), np.asarray(pos, dtype=np.float64),
                      np.asarray(mat, dtype=np.float64), np.asarray(rgba, dtype=np.float32))
  scn.ngeom += 1
  return g


def _line(scn, p0, p1, width, rgba):
  g = _add(scn, mujoco.mjtGeom.mjGEOM_LINE, (0, 0, 0), (0, 0, 0), rgba)
  if g is not None:
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width,
                         np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64))


def _height_rgba(rel):
  r = float(np.clip(rel / 0.2, -1.0, 1.0))
  if r >= 0:
    return (0.2 + 0.8 * r, 0.9 - 0.7 * r, 0.2, 0.55)
  return (0.2, 0.9 + 0.5 * r, 0.3 - 0.7 * r, 0.55)


def draw(scn, env, skill, eid, n_rays=48):
  scene = env.scene
  sensors = {s for s in scene.sensors} if hasattr(scene, "sensors") else set()
  try:
    mid = scene["mid360"]
  except Exception:
    mid = None
  if mid is not None:
    d = mid.data
    org = d.pos_w[eid].detach().cpu().numpy()
    hit = d.hit_pos_w[eid].detach().cpu().numpy()
    ok = (d.distances[eid] > 0).detach().cpu().numpy()
    idx = np.nonzero(ok)[0]
    for j in idx[:: max(1, len(idx) // n_rays)][:n_rays]:
      _line(scn, org, hit[j], 1.0, (0.2, 1.0, 0.3, 0.35))
    for j in idx:
      _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, (0.012, 0, 0), hit[j], (0.1, 1.0, 0.2, 0.9))
    try:
      tof = scene["tof"].data
      th = tof.hit_pos_w[eid].detach().cpu().numpy()
      tk = (tof.distances[eid] > 0).detach().cpu().numpy()
      to = tof.pos_w[eid].detach().cpu().numpy()
      for j in np.nonzero(tk)[0][::4]:
        _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, (0.012, 0, 0), th[j], (1.0, 0.55, 0.0, 0.95))
      for j in np.nonzero(tk)[0][::16]:
        _line(scn, to, th[j], 1.0, (1.0, 0.55, 0.0, 0.35))
    except Exception:
      pass
  # perceived elevation map tiles
  perc = getattr(skill, "perc", None)
  robot = skill.robot
  base = robot.data.root_link_pos_w[eid].detach().cpu().numpy()
  yaw = float(robot.data.heading_w[eid].item())
  cy, sy = np.cos(yaw), np.sin(yaw)
  rot = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]).flatten()
  if perc is not None:
    hmap = perc.map_h[eid].detach().cpu().numpy()
    kmap = perc.map_k[eid].detach().cpu().numpy()
    g0 = float(perc.ground_est[eid].item())
    xs = perc.xs.detach().cpu().numpy()
    ys = perc.ys.detach().cpu().numpy()
    for iy in range(len(ys)):
      for ix in range(len(xs)):
        if not kmap[iy, ix]:
          continue
        x, y = xs[ix], ys[iy]
        p = (base[0] + cy * x - sy * y, base[1] + sy * x + cy * y, hmap[iy, ix] + 0.005)
        _add(scn, mujoco.mjtGeom.mjGEOM_BOX, (0.045, 0.045, 0.004), p, _height_rgba(hmap[iy, ix] - g0), rot)
  else:
    try:
      fs = scene["fwd_scan"].data
      fh = fs.hit_pos_w[eid].detach().cpu().numpy()
      fk = (fs.distances[eid] > 0).detach().cpu().numpy()
      for j in np.nonzero(fk)[0]:
        _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, (0.01, 0, 0), fh[j], (1.0, 1.0, 1.0, 0.8))
    except Exception:
      pass
  # jump phase indicator
  ph = int(skill.phase[eid].item())
  _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, (0.035, 0, 0), base + np.array([0, 0, 0.45]), PHASE_RGBA[ph])
