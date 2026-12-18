"""Batched RMUC-style field for locomotion training and evaluation."""
import copy
from dataclasses import dataclass
import json
import math
import os

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
import torch
from mjlab.envs import mdp
from wheelleg.env import WHEEL_GEOMS
from wheelleg.field_driver import field_driver


@dataclass(frozen=True)
class Route:
  name: str
  x: float
  y: float
  yaw: float
  gate: float           # both wheels must pass this station along the route
  deck: float           # sample on the intended solid for the support check
  hold: float


ROUTES = (
  Route('road_lip', -9.78, -2.83, -89, .945, 1.2, .50),
  Route('highland_lip', -4.14, 3.79, -40, 1.345, 1.65, .50),
  Route('ripples', -9.65, -6.60, 0, 3.43, 3.58, .30),
  Route('ramp_up', -6., -4.45, 180, 2.30, 2.55, .30),
  Route('ramp_down', -9.10, -4.45, 0, 2.55, 2.75, .30),
  Route('flat', -10., -2., 0, 3.6, 3.8, .24),
)



def reset_pose(env, env_ids):
  if not hasattr(env, '_speed_start'):
    mdp.reset_root_state_uniform(env, env_ids, pose_range={}, velocity_range={})
    return
  r = env.scene['robot']
  row = env._speed_start[env_ids]
  a = row[:, 3] * .5
  q = torch.stack((a.cos(), a * 0, a * 0, a.sin()), 1)
  r.write_root_link_pose_to_sim(torch.cat((row[:, :3], q), 1), env_ids=env_ids)
  r.write_root_link_velocity_to_sim(torch.zeros(len(row), 6, device=env.device), env_ids=env_ids)
  if hasattr(env, '_ovt_steps'):
    env._ovt_steps[env_ids] = 0


class Arena:
  def __init__(self, base, n, seed, terrain_scale=1., manual=False):
    self.e, self.w, self.low = field_driver(
      False, base, (-10., -2.), 0., num_envs=n, reset_base=reset_pose,
      seed=seed, continuous_student=True, terrain_scale=terrain_scale, manual_respawn=manual,
    )
    e = self.e
    self.tw = e.command_manager.get_term('twist')
    self.r = e.scene['robot']
    self.dev = e.device
    if manual:
      e.cfg.auto_reset = True
    if self.tw.cfg.v_max < 3.6:
      raise ValueError('Use a continuous-hip checkpoint with the 3.6 m/s command range')
    self.ids = self.r.find_geoms(WHEEL_GEOMS, preserve_order=True)[0]
    m = copy.copy(e.sim.mj_model)
    m.geom_rgba[m.geom_group == 3, 3] = 1.
    d = mujoco.MjData(m)
    d.qpos[:3] = [0, 0, 6]
    mujoco.mj_forward(m, d)
    mask = np.eye(6, dtype='u1')[3]
    hit = np.zeros(1, np.int32)
    down = np.array([0., 0., -1.])

    def ray(xy):
      dist = mujoco.mj_ray(m, d, np.r_[xy, 4.], down, mask, True, -1, hit)
      return (4. - dist, m.geom(hit[0]).name.split('/')[-1].rsplit('_', 1)[0]) if dist >= 0 else (-9., 'miss')

    atlas, xy, yaw, z0, gate, hold, approach, crest = [], [], [], [], [], [], [], []
    for side in (1, -1):
      for route in ROUTES:
        o = np.array([route.x, route.y]) * side
        h = math.radians(route.yaw) + (math.pi if side < 0 else 0.)
        u = np.array([math.cos(h), math.sin(h)])
        v = np.array([-u[1], u[0]])
        z, goal = ray(o + route.deck * u)
        assert goal.startswith('field_c')
        approach.append(ray(o + (route.gate - .34) * u)[0])
        crest.append(max(ray(o + s * u)[0] for s in np.arange(route.gate - .23, route.gate - .065, .01)))
        grid = np.full((129, 41), -9., dtype='f4')
        for i, j in np.ndindex(grid.shape):
          if i * .05 < route.gate - .06:
            continue
          z, sid = ray(o + i * .05 * u + (j * .05 - 1.) * v)
          if sid == goal:
            grid[i, j] = z
        atlas.append(grid)
        xy.append(o)
        yaw.append(h)
        z0.append(max(.36, ray(o)[0] + .32))
        gate.append(route.gate)
        hold.append(route.hold)

    def tensor(x):
      return torch.tensor(np.asarray(x), dtype=torch.float32, device=self.dev)

    self.atlas, self.orig, self.yaw, self.z0, self.gate, self.hold = map(
      tensor, (atlas, xy, yaw, z0, gate, hold)
    )
    self.approach_z, self.crest_z = map(tensor, (approach, crest))

  @torch.inference_mode()
  def run(
    self, route, noise, seed, fixed=3.6, cap=3.6,
    form_weight=None, clean=False, distiller=None,
  ):
    e = self.e
    n = e.num_envs
    dt = e.step_dt
    dev = self.dev
    rt = torch.as_tensor(route, device=dev)
    nominal = self.yaw[rt]
    u = torch.stack((nominal.cos(), nominal.sin()), 1)
    v = torch.stack((-u[:, 1], u[:, 0]), 1)
    j = torch.as_tensor(noise, dtype=torch.float32, device=dev)
    xy = self.orig[rt] + u * j[:, :1] + v * j[:, 1:2]
    heading = nominal + j[:, 2]
    e._speed_start = torch.cat((xy, self.z0[rt, None] + j[:, 3:4], heading[:, None]), 1)
    torch.manual_seed(seed)
    perc = e.command_manager.get_term('skill').perc
    perc.slot = perc.step_i = 0
    self.tw.set_inputs(v_cmd=0., phi_g=heading, spin=False)
    obs, _ = self.w.reset()
    if distiller is not None:
      distiller.reset()
    new = lambda: torch.zeros(n, device=dev)
    dead = new().bool()
    won = dead.clone()
    failed = dead.clone()
    hold = new()
    age = torch.full((n, 2), 1., device=dev)
    best = new()
    clock = new()
    speed_sum = new()
    vel_sum = new()
    min_cmd = new() + cap
    max_cmd = new()
    steps = new()
    settle = round(.8 / dt)
    fixed_cmd = (
      torch.as_tensor(fixed, dtype=torch.float32, device=dev).expand(n)
      if np.ndim(fixed) > 0 else torch.full_like(hold, float(fixed))
    )
    for k in range(settle + round(4.5 / dt)):
      go = k >= settle
      cmd = fixed_cmd if go else new()
      self.tw.set_inputs(v_cmd=torch.where(dead, 0., cmd), phi_g=nominal, spin=False)
      request = torch.full_like(cmd, cap) if go else new()
      request = torch.where(dead, 0., request)
      action = distiller.step(obs, request, None, cmd, ~dead) if distiller is not None else self.low(obs).clamp(-1.5, 1.5)
      obs, _, term, _ = self.w.step(action)
      r = self.r.data
      up = -r.projected_gravity_b[:, 2]
      local = r.geom_pos_w[:, self.ids] - torch.nn.functional.pad(self.orig[rt], (0, 1))[:, None, :]
      ds = (local[:, :, :2] * u[:, None, :]).sum(2)
      lat = (local[:, :, :2] * v[:, None, :]).sum(2)
      fault = (up < .5) | term.bool() | (lat.abs().amax(1) > .90) | (ds.amin(1) < -.9)
      if go:
        active = ~dead
        steps += active.float()
        clock += dt * active
        speed_sum += active * cmd
        vel_sum += active * r.root_link_lin_vel_b[:, 0].nan_to_num().clamp(-5., 5.)
        min_cmd = torch.where(active, torch.minimum(min_cmd, cmd), min_cmd)
        max_cmd = torch.where(active, torch.maximum(max_cmd, cmd), max_cmd)
        ix = (ds / .05).round().long()
        iy = ((lat + 1.) / .05).round().long()
        floor = self.atlas[rt[:, None], ix.clamp(0, 128), iy.clamp(0, 40)]
        contact = e.scene['wheel_contact'].data.found.reshape(n, 2) > 0
        top = contact & ((local[:, :, 2] - .058 - floor).abs() < .026) & (ix <= 128) & (lat.abs() < .75) & (ds > self.gate[rt, None])
        age = torch.where(top, 0., age + dt)
        stable = (
          (age <= .060001).all(1) & (up > .94) & (ds.amin(1) > self.gate[rt]) & (lat.abs().amax(1) < .75)
          & ~(e.scene['body_contact'].data.found > 0).any(1) & (r.root_link_lin_vel_w[:, 2].abs() < .3)
        )
        hold = torch.where(stable & active, hold + dt, 0.)
        won |= active & ~fault & (hold >= self.hold[rt] - 1.e-6)
        best = torch.where(active, torch.maximum(best, (ds.amin(1) / self.gate[rt]).nan_to_num().clamp(0, 1)), best)
      failed |= ~dead & fault
      dead |= won | failed
      if k % 8 == 0 and dead.all():
        break
    score = 5. * won.float() - 3. * failed.float() + best - 0.22 * clock - 1. * (~dead).float()
    return {
      key: val.cpu().numpy()
      for key, val in dict(
        score=score, success=won, failed=failed, progress=best,
        secs=clock, cmd=speed_sum / steps.clamp_min(1), vx=vel_sum / steps.clamp_min(1),
        cmd_span=torch.where(steps > 0, max_cmd - min_cmd, 0.),
        **(form.metrics() if form is not None else {}),
      ).items()
    }


def jitter(rng, n):
  return rng.uniform([-0.23, -.13, -.065, -.025], [.23, .13, .065, .025], size=(n, 4))


def place(a, xy, z, h, seed):
  a.e._speed_start = torch.cat((xy, z[:, None], h[:, None]), 1)
  a.tw.set_inputs(v_cmd=0.0, phi_g=h, spin=False)
  torch.manual_seed(seed)
  perc = a.e.command_manager.get_term('skill').perc
  perc.slot = perc.step_i = 0
  return a.w.reset()[0]


def write(path, data):
  tmp = path.with_suffix('.tmp')
  tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
  tmp.replace(path)


def stats(rt, r):
  result = []
  for i in range(6):
    m = rt % 6 == i
    ok = m & r['success']
    result.append(dict(
      n=int(m.sum()),
      passed=int(ok.sum()),
      clean=int((ok & r['clean_form']).sum()),
      time=round(float(r['secs'][ok].mean()), 3) if ok.any() else None,
    ))
  return result
