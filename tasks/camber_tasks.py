"""Sustained multi-angle side-slope (camber) arena & PPO task for true <2 deg roll leveling.

Builds parallel 32 m long corridors with slopes 0, +-8, +-12, +-15, +-18 deg so
robots cruise continuously along sustained side-slopes (plus flat lanes for
symmetry preservation) and learn full differential leg extension (~11+ cm).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput

from mjlab.utils.lab_api.math import quat_apply_inverse

from wheelleg import modes as MD, righting as R, student as ST
from wheelleg.env import WHEEL_BODIES


def wheel_body_offsets(e, wb_ids):
  """Return wheel positions relative to base_link in body frame: [N, 2, 3]."""
  r = e.scene['robot'].data
  rel_w = r.body_com_pos_w[:, wb_ids, :] - r.root_link_pos_w[:, None, :]
  q = r.root_link_quat_w[:, None, :].expand(-1, len(wb_ids), -1)
  return quat_apply_inverse(q.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(-1, len(wb_ids), 3)

SLOPE_LANES_DEG = (0.0, -8.0, 8.0, -12.0, 12.0, -15.0, 15.0, -18.0, 18.0)
LANE_W = 5.0
LANE_L = 44.0
SLAB_THICK = 0.08


def _roll_quat(roll_rad: float) -> tuple[float, float, float, float]:
  return (math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad), 0.0, 0.0)


@dataclass(kw_only=True)
class CamberLanesTerrainCfg(SubTerrainCfg):
  size: tuple[float, float] = (48.0, 50.0)

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    sx, sy = self.size
    box = mujoco.mjtGeom.mjGEOM_BOX
    geoms: list[TerrainGeometry] = []

    def add_box(pos, half_size, quat=(1.0, 0.0, 0.0, 0.0), color=(0.40, 0.44, 0.48, 1.0)):
      g = body.add_geom(
        type=box,
        size=tuple(float(v) for v in half_size),
        pos=tuple(float(v) for v in pos),
        quat=tuple(float(v) for v in quat),
      )
      geoms.append(TerrainGeometry(geom=g, color=color))

    # Base floor
    add_box((sx / 2, sy / 2, -0.05), (sx / 2, sy / 2, 0.05), color=(0.28, 0.30, 0.34, 1.0))

    n_lanes = len(SLOPE_LANES_DEG)
    y_start = 0.5 * (sy - n_lanes * LANE_W)
    for i, sdeg in enumerate(SLOPE_LANES_DEG):
      cy = y_start + (i + 0.5) * LANE_W
      if abs(sdeg) < 1e-3:
        continue
      rad = math.radians(sdeg)
      z_c = 0.5 * (LANE_W - 0.3) * math.tan(abs(rad)) - 0.5 * SLAB_THICK * math.cos(abs(rad)) + 0.03
      c = (0.34, 0.48, 0.64, 1.0) if sdeg > 0 else (0.48, 0.38, 0.58, 1.0)
      add_box((sx / 2, cy, z_c), (LANE_L / 2, (LANE_W - 0.3) / 2, SLAB_THICK / 2), _roll_quat(rad), color=c)

    return TerrainOutput(origin=np.array([sx / 2, sy / 2, 0.0]), geometries=geoms)


class CamberLanesArena:
  """Parallel CUDA MuJoCo arena with sustained 0..+-18 deg side-slope corridors."""

  def __init__(self, num_envs: int, seed: int = 4401):
    cfg = ST.student_env_cfg(play=True)
    gen = TerrainGeneratorCfg(
      size=(48.0, 50.0), border_width=0.0, num_rows=1, num_cols=1, curriculum=False,
      sub_terrains={'camber_lanes': CamberLanesTerrainCfg()},
      add_lights=True,
    )
    cfg.scene.terrain = TerrainEntityCfg(terrain_type='generator', terrain_generator=gen, max_init_terrain_level=0)
    cfg.scene.num_envs = num_envs
    cfg.curriculum = {}
    cfg.events.pop('push_robot', None)
    cfg.events['reset_base'].params['pose_range'].update({'x': (0.0, 0.0), 'y': (0.0, 0.0), 'z': (0.05, 0.05), 'yaw': (0.0, 0.0)})
    cfg.commands['skill'].assist_prob = (0.0, 0.0)
    cfg.commands['skill'].random_jump_rate = 0.0
    tw = cfg.commands['twist']
    cfg.commands['twist'] = MD.ModeCommandCfg(
      entity_name=tw.entity_name, resampling_time_range=(1e9, 1e9), rel_standing_envs=0.0,
      rel_heading_envs=0.0, rel_forward_envs=0.0, heading_command=False,
      ranges=tw.ranges, v_max=3.6, edge_speed=0.0, stabilize_sensor=True,
    )
    cfg.episode_length_s = 3600.0
    cfg.terminations.pop('out_of_terrain_bounds', None)
    cfg.terminations.pop('time_out', None)
    cfg.seed = seed

    self.e = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
    self.w = RslRlVecEnvWrapper(self.e)
    self.r = self.e.scene['robot']
    self.tw = self.e.command_manager.get_term('twist')
    self.dev = self.e.device
    self.wb_ids = self.r.find_bodies(WHEEL_BODIES, preserve_order=True)[0]

    # Precompute world-frame Y centers and surface Z at lane center (terrain origin is at sx/2, sy/2)
    n_lanes = len(SLOPE_LANES_DEG)
    self.lane_y = np.array([(i - 0.5 * (n_lanes - 1)) * LANE_W for i in range(n_lanes)], dtype=np.float32)
    self.lane_z = np.zeros(n_lanes, dtype=np.float32)
    for i, sdeg in enumerate(SLOPE_LANES_DEG):
      if abs(sdeg) > 1e-3:
        rad = math.radians(abs(sdeg))
        z_c = 0.5 * (LANE_W - 0.3) * math.tan(rad) - 0.5 * SLAB_THICK * math.cos(rad) + 0.03
        self.lane_z[i] = z_c + 0.5 * SLAB_THICK / math.cos(rad)

  def close(self):
    self.w.close()


class SustainedCamberLeveling:
  """Continuous driving along 0..+-18 deg side-slope corridors with active differential-leg roll leveling."""

  def __init__(self, arena: CamberLanesArena):
    self.a = arena
    self.dev = arena.dev
    self.n = arena.e.num_envs

  @torch.inference_mode()
  def run(self, pol, seed: int, eval_mode: bool = False, seconds: float = 8.0, warm_h=None, warm_prob: float = 0.5):
    a = self.a; e = a.e; r = a.r.data; n = self.n; dt = e.step_dt; dev = self.dev
    rng = np.random.default_rng(seed)
    ten = lambda x: torch.as_tensor(x, device=dev, dtype=torch.float32)

    n_lanes = len(SLOPE_LANES_DEG)
    if eval_mode:
      lane_idx = np.arange(n) % n_lanes
    else:
      # 25% flat sprint lane + 75% sloped lanes so both flat 3.6 m/s and 15 deg camber stay sharp
      p_lanes = np.array([0.25] + [0.75 / (n_lanes - 1)] * (n_lanes - 1), dtype=np.float64)
      lane_idx = rng.choice(n_lanes, size=n, p=p_lanes)
    lane_deg_np = np.array([SLOPE_LANES_DEG[i] for i in lane_idx], dtype=np.float32)

    # Spawn near -X end driving +X (half reversed driving -X from +X end during training)
    dir_sign = np.ones(n, dtype=np.float32) if eval_mode else rng.choice([-1.0, 1.0], size=n).astype(np.float32)
    x0 = -dir_sign * rng.uniform(16.0, 19.5, size=n).astype(np.float32)
    y0 = a.lane_y[lane_idx] + (0.0 if eval_mode else rng.uniform(-0.45, 0.45, size=n).astype(np.float32))
    # Adjust surface Z for y offset on sloped lane
    dy = y0 - a.lane_y[lane_idx]
    z_surf = a.lane_z[lane_idx] + dy * np.tan(np.radians(lane_deg_np))
    z0 = z_surf + 0.28
    h0_np = np.where(dir_sign > 0, 0.0, math.pi).astype(np.float32)

    if eval_mode:
      v_cmd_np = np.full(n, 3.6, dtype=np.float32)
    else:
      u = rng.random(n)
      v_cmd_np = np.where(u < 0.60, 3.6, rng.uniform(2.0, 3.6, size=n)).astype(np.float32)

    obs, _ = a.w.reset()
    pos = torch.stack((ten(x0), ten(y0), ten(z0)), dim=1)
    h0 = ten(h0_np)
    quat = torch.zeros((n, 4), device=dev)
    quat[:, 0] = torch.cos(0.5 * h0)
    quat[:, 3] = torch.sin(0.5 * h0)
    a.r.write_root_link_pose_to_sim(torch.cat((pos, quat), 1))
    a.r.write_root_link_velocity_to_sim(torch.zeros((n, 6), device=dev))
    e.sim.forward()
    obs = e.observation_manager.compute()

    pol.reset()
    if warm_h is not None and warm_prob > 0.0:
      use_warm = torch.rand(n, device=dev) < warm_prob if warm_prob < 1.0 else torch.ones(n, dtype=torch.bool, device=dev)
      pol.h[:, use_warm, :] = warm_h[:, use_warm, :]

    v_cmd = ten(v_cmd_np)
    phi = h0.clone()
    lane_y_t = ten(a.lane_y[lane_idx])
    lane_deg_t = ten(lane_deg_np)
    dir_t = ten(dir_sign)

    fail = torch.zeros(n, dtype=torch.bool, device=dev)
    prev_act = torch.zeros(n, 6, device=dev)
    roll_sum = torch.zeros(n, device=dev)
    diff_sum = torch.zeros(n, device=dev)
    vx_sum = torch.zeros(n, device=dev)
    cnt = torch.zeros(n, device=dev)

    settle_steps = round(0.60 / dt)
    total_steps = settle_steps + round(seconds / dt)
    rl = getattr(pol, 'optimizing', False)

    for k in range(total_steps):
      go = k >= settle_steps
      active = ~fail
      g_act = active & go

      # Gentle lane-keeping heading correction so robot stays centered on its sloped slab
      y_err = r.root_link_pos_w[:, 1] - lane_y_t
      phi_tgt = h0 + (-0.28 * y_err * dir_t).clamp(-0.22, 0.22)
      phi = torch.where(g_act, phi_tgt, phi)

      req = torch.where(g_act, v_cmd, torch.zeros_like(v_cmd))
      a.tw.set_inputs(v_cmd=req, phi_g=phi, spin=False, sensor_yaw=phi)

      act = pol.step(obs, req, None, req, g_act) if hasattr(pol, 'step') else pol.action(obs, req)
      obs, _, done, _ = a.w.step(act)

      up, wc, body, height, _, _ = R.measures(e)
      vx = r.root_link_lin_vel_b[:, 0]
      vy = r.root_link_lin_vel_b[:, 1]
      wx = r.root_link_ang_vel_b[:, 0]
      wz = r.root_link_ang_vel_b[:, 2]
      gy = r.projected_gravity_b[:, 1]
      vx_tgt = a.tw.vel_command_b[:, 0]
      wz_tgt = a.tw.vel_command_b[:, 2]

      oob = (r.root_link_pos_w[:, 0].abs() > 21.0) | ((r.root_link_pos_w[:, 1] - lane_y_t).abs() > 2.0)
      new_fail = active & (done.bool() | (up < 0.5) | oob)
      fail |= new_fail

      if go:
        alive = g_act & ~new_fail
        wb_b = wheel_body_offsets(e, a.wb_ids)
        wdz = wb_b[:, :, 2]
        leg_diff = (wdz[:, 0] - wdz[:, 1]).abs()
        roll_deg = torch.asin(gy.clamp(-1.0, 1.0)).abs() * (180.0 / math.pi)
        if k >= settle_steps + 25:
          roll_sum += roll_deg * alive.float()
          diff_sum += leg_diff * alive.float()
          vx_sum += vx * alive.float()
          cnt += alive.float()

        if rl:
          r_vx = (
            2.40 * torch.exp(-((vx - vx_tgt) / 0.48).square())
            + 0.45 * (vx / vx_tgt.clamp_min(1.0)).clamp(-1.0, 1.15)
            - 0.25 * (vx - vx_tgt).square().clamp(max=9.0)
          )
          r_wz = 0.7 * torch.exp(-((wz - wz_tgt) / 0.55).square())
          r_up = 0.4 * up.clamp(0.0, 1.0).square() - 2.0 * (1.0 - up).clamp(min=0.0)
          # Strong multi-scale roll leveling reward: pulls 18 deg -> 5 deg -> <1 deg
          r_roll = (
            2.20 * torch.exp(-(gy / 0.25).square())
            + 2.40 * torch.exp(-(gy / 0.07).square())
            + 1.60 * torch.exp(-(gy / 0.025).square())
            - 14.0 * gy.square().clamp(max=0.5)
            - 2.80 * gy.abs()
            - 0.18 * wx.square().clamp(max=9.0)
          )
          # Keep both wheels grounded and chassis height comfortable (~0.23 m)
          r_smooth = (
            -0.30 * vy.square().clamp(max=4.0)
            - 0.45 * (~wc.all(1)).float()
            - 2.00 * (height - 0.23).square().clamp(max=0.25)
            - 0.05 * (act - prev_act).square().mean(1)
          )
          fail_pen = -12.0 * new_fail.float()
          if getattr(pol, 'multi_head', False):
            r_h0 = 0.20 * (r_vx + r_wz)
            r_h1 = 0.20 * (r_up - 0.5 * body.float()) + fail_pen
            r_h2 = 0.25 * r_roll
            r_h3 = 0.20 * r_smooth
            reward = torch.stack((r_h0, r_h1, r_h2, r_h3), dim=-1)
          else:
            reward = 0.20 * (r_vx + r_wz + r_up + r_roll + r_smooth) + fail_pen
          pol.observe(reward, g_act, new_fail | (k + 1 == total_steps))
      prev_act = act.detach()
      if bool(fail.all()):
        break

    mean_roll = (roll_sum / cnt.clamp_min(1.0)).cpu().numpy()
    mean_diff = (diff_sum / cnt.clamp_min(1.0)).cpu().numpy() * 100.0
    mean_vx = (vx_sum / cnt.clamp_min(1.0)).cpu().numpy()
    surv = (~fail).cpu().numpy()
    return dict(
      survived=surv, lane_deg=lane_deg_np,
      roll_deg=mean_roll, leg_diff_cm=mean_diff, vx=mean_vx,
    )


def summarize_camber(rec):
  deg = np.abs(rec['lane_deg'])
  m0 = deg < 1.0
  m15 = (deg >= 14.0) & (deg <= 16.0)
  m_all = deg > 1.0
  return dict(
    surv=round(float(rec['survived'].mean()), 3),
    flat_roll=round(float(rec['roll_deg'][m0].mean()), 2) if m0.any() else 0.0,
    s15_roll=round(float(rec['roll_deg'][m15].mean()), 2) if m15.any() else 0.0,
    s15_diff=round(float(rec['leg_diff_cm'][m15].mean()), 2) if m15.any() else 0.0,
    slope_roll=round(float(rec['roll_deg'][m_all].mean()), 2) if m_all.any() else 0.0,
    vx=round(float(rec['vx'].mean()), 2),
  )
