"""Unified continuous-transition AME-2 curriculum arena (Stages 0, 1, and 2).

Eight heterogeneous 26 m x 6 m tracks x 10 difficulty rows (0.0 -> 1.0) covering
every locomotion skill needed before AME-2 perceptive distillation:

  0. flat_agility         : fast bidirectional driving (-2.2..+3.6 m/s), abrupt
                            reversals, hard braking, heading steps, fast spin
  1. road_wall_chain      : 0.04..0.38 m wall lip -> deck -> drop -> 2nd wall
  2. highland_wall_chain  : 0.04..0.42 m wall lip -> 0.35 m deck -> deep drop -> step
  3. fortress_stairs_chain: 2-step stairs up -> terrace -> 2-step down -> repeat
  4. narrow_beam_chain    : 3x elevated narrow hurdle beams with real open underside
  5. ramp_ripples_chain   : ripples -> 6..21 deg double-sided highland ramp -> ripples
  6. camber_corridor      : sustained +-3..+-19 deg lateral side-slope corridor
  7. mixed_parkour_chain  : chained ripples -> wall+drop -> beam -> stairs -> ramp

Stage 1 ('teacher'): uses ONLY fast downward + upward ground-truth elevation scans
(no Mid-360/ToF raytracing, no hand-crafted jump skill phase machine), enabling
2048-4096 parallel environments on a single RTX 4090.
Stage 2 ('student'): adds realistic Mid-360 + ToF sensors (60 ms delay, occlusion,
drift) alongside the exact ground-truth scans used strictly for Teacher labels
and the asymmetric privileged MoE critic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput

from wheelleg import ame2_teacher as AT, env as T, righting as R, student as ST, wall_course as WC
from wheelleg.perception import Mid360PatternCfg, PerceptionCfg, PerceptionModel, ToFPatternCfg

TILE_X = 26.0
TILE_Y = 6.0
ORIGIN_X = 2.0
FINISH_DX = 21.0
NUM_ROWS = 10
TRACK_NAMES = (
  'flat_agility',
  'road_wall_chain',
  'highland_wall_chain',
  'fortress_stairs_chain',
  'narrow_beam_chain',
  'ramp_ripples_chain',
  'camber_corridor',
  'mixed_parkour_chain',
)
NUM_TRACKS = len(TRACK_NAMES)


def _pitch_quat(pitch: float) -> tuple[float, float, float, float]:
  return (math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0)


def _roll_quat(roll: float) -> tuple[float, float, float, float]:
  return (math.cos(0.5 * roll), math.sin(0.5 * roll), 0.0, 0.0)


def _add_box(body, geoms: list, pos, half_size, quat=(1.0, 0.0, 0.0, 0.0), color=(0.44, 0.47, 0.50, 1.0)):
  g = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=tuple(float(v) for v in pos),
    size=tuple(float(v) for v in half_size),
    quat=tuple(float(v) for v in quat),
  )
  geoms.append(TerrainGeometry(geom=g, color=color))


@dataclass(kw_only=True)
class CourseTrackCfg(SubTerrainCfg):
  """Procedural 26 m x 6 m continuous-transition track parameterized by kind & difficulty."""

  kind: int = 0
  size: tuple[float, float] = (TILE_X, TILE_Y)

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    del rng
    d = float(np.clip(difficulty, 0.0, 1.0))
    body = spec.body('terrain')
    sx, sy = self.size
    cy = sy / 2.0
    w_obs = 4.6
    geoms: list[TerrainGeometry] = []

    # Solid base floor covering full tile
    _add_box(body, geoms, (sx / 2.0, cy, -0.05), (sx / 2.0, sy / 2.0, 0.05), color=(0.30, 0.33, 0.36, 1.0))
    origin_z = 0.0

    def add_wall_deck(x0: float, h_lip: float, h_deck: float, deck_len: float, lip_w: float = 0.16):
      _add_box(body, geoms, (x0 + lip_w / 2.0, cy, h_lip / 2.0), (lip_w / 2.0, w_obs / 2.0, h_lip / 2.0),
               color=(0.64, 0.34, 0.28, 1.0))
      _add_box(body, geoms, (x0 + lip_w + deck_len / 2.0, cy, h_deck / 2.0),
               (deck_len / 2.0, w_obs / 2.0, h_deck / 2.0), color=(0.50, 0.38, 0.34, 1.0))

    def add_stairs2(x0: float, h1: float, h2: float, tread: float = 0.95, deck_len: float = 2.2):
      total_l = deck_len + 2.0 * tread
      _add_box(body, geoms, (x0 + total_l / 2.0, cy, h1 / 2.0), (total_l / 2.0, w_obs / 2.0, h1 / 2.0),
               color=(0.30, 0.45, 0.62, 1.0))
      _add_box(body, geoms, (x0 + tread + deck_len / 2.0, cy, h1 + h2 / 2.0),
               (deck_len / 2.0, w_obs / 2.0, h2 / 2.0), color=(0.24, 0.38, 0.56, 1.0))

    def add_beam(x0: float, h_top: float, depth: float = 0.34, span: float = 3.2):
      thick = min(0.08, h_top)
      _add_box(body, geoms, (x0 + depth / 2.0, cy, h_top - thick / 2.0),
               (depth / 2.0, span / 2.0, thick / 2.0), color=(0.72, 0.54, 0.22, 1.0))
      post_h = h_top - thick
      if post_h > 0.01:
        for sgn in (-1.0, 1.0):
          _add_box(body, geoms, (x0 + depth / 2.0, cy + sgn * (span / 2.0 + 0.08), post_h / 2.0),
                   (depth / 2.0, 0.08, post_h / 2.0), color=(0.40, 0.40, 0.44, 1.0))

    def add_ripples(x0: float, count: int, h_bar: float, spacing: float = 0.62, width: float = 0.22):
      for i in range(count):
        _add_box(body, geoms, (x0 + i * spacing, cy, h_bar / 2.0), (width / 2.0, w_obs / 2.0, h_bar / 2.0),
                 color=(0.54, 0.48, 0.36, 1.0))

    def add_ramp(x0: float, slope_deg: float, h_crest: float, crest_len: float = 1.6):
      rad = math.radians(slope_deg)
      run = h_crest / math.tan(rad)
      hyp = math.hypot(run, h_crest)
      thick = 0.08
      z_c = max(0.02, 0.5 * h_crest - 0.5 * thick * math.cos(rad))
      _add_box(body, geoms, (x0 + run / 2.0, cy, z_c), (hyp / 2.0, w_obs / 2.0, thick / 2.0),
               _pitch_quat(-rad), color=(0.36, 0.56, 0.48, 1.0))
      _add_box(body, geoms, (x0 + run + crest_len / 2.0, cy, h_crest / 2.0),
               (crest_len / 2.0, w_obs / 2.0, h_crest / 2.0), color=(0.30, 0.50, 0.44, 1.0))
      _add_box(body, geoms, (x0 + run + crest_len + run / 2.0, cy, z_c), (hyp / 2.0, w_obs / 2.0, thick / 2.0),
               _pitch_quat(rad), color=(0.36, 0.56, 0.48, 1.0))

    if self.kind == 0:
      # Track 0: Flat bidirectional agility & rapid velocity/yaw tracking
      pass

    elif self.kind == 1:
      # Track 1: Road wall lip (0.04..0.38 m) -> lower deck (0.03..0.20 m) -> drop -> 2nd wall
      add_wall_deck(ORIGIN_X + 3.0, 0.04 + 0.34 * d, 0.03 + 0.17 * d, deck_len=3.4)
      add_wall_deck(ORIGIN_X + 11.2, 0.04 + 0.30 * d, 0.03 + 0.21 * d, deck_len=3.6)

    elif self.kind == 2:
      # Track 2: Highland wall lip (0.04..0.42 m) -> high deck (0.04..0.35 m) -> deep drop -> step
      add_wall_deck(ORIGIN_X + 3.0, 0.04 + 0.38 * d, 0.04 + 0.31 * d, deck_len=3.8)
      add_wall_deck(ORIGIN_X + 11.8, 0.04 + 0.26 * d, 0.04 + 0.22 * d, deck_len=3.2)

    elif self.kind == 3:
      # Track 3: Fortress two-step stairs up -> terrace -> down -> second stairs
      add_stairs2(ORIGIN_X + 2.8, 0.04 + 0.21 * d, 0.03 + 0.14 * d, tread=0.95, deck_len=2.2)
      add_stairs2(ORIGIN_X + 11.8, 0.04 + 0.19 * d, 0.03 + 0.15 * d, tread=0.90, deck_len=2.0)

    elif self.kind == 4:
      # Track 4: Elevated narrow hurdle beams with real open underside (3x chain)
      add_beam(ORIGIN_X + 3.2, 0.06 + 0.25 * d)
      add_beam(ORIGIN_X + 9.2, 0.06 + 0.22 * d)
      add_beam(ORIGIN_X + 15.2, 0.06 + 0.25 * d)

    elif self.kind == 5:
      # Track 5: Speed-bump ripples -> steep double-sided highland ramp -> sharper washboard ripples
      add_ripples(ORIGIN_X + 2.4, count=5, h_bar=0.02 + 0.065 * d)
      add_ramp(ORIGIN_X + 6.6, slope_deg=6.0 + 15.0 * d, h_crest=0.08 + 0.36 * d, crest_len=1.5)
      add_ripples(ORIGIN_X + 15.8, count=6, h_bar=0.02 + 0.085 * d, spacing=0.52, width=0.20)

    elif self.kind == 6:
      # Track 6: Sustained lateral camber side-slope corridor (+-3..+-19 deg, alternating sign by row)
      row_idx = int(round(d * (NUM_ROWS - 1)))
      sign = 1.0 if (row_idx % 2 == 0) else -1.0
      deg = 3.0 + 16.0 * d
      rad = math.radians(sign * deg)
      slab_w = 4.6
      slab_l = 23.0
      thick = 0.08
      z_c = 0.5 * slab_w * math.tan(abs(rad)) - 0.5 * thick * math.cos(abs(rad)) + 0.04
      _add_box(body, geoms, (sx / 2.0, cy, z_c), (slab_l / 2.0, slab_w / 2.0, thick / 2.0),
               _roll_quat(rad), color=(0.34, 0.48, 0.66, 1.0) if sign > 0 else (0.48, 0.38, 0.58, 1.0))
      origin_z = z_c + 0.5 * thick / math.cos(abs(rad))

    elif self.kind == 7:
      # Track 7: Heterogeneous multi-obstacle parkour transition chain
      add_ripples(ORIGIN_X + 2.0, count=4, h_bar=0.02 + 0.055 * d, spacing=0.58)
      add_wall_deck(ORIGIN_X + 5.2, 0.04 + 0.33 * d, 0.03 + 0.17 * d, deck_len=2.8)
      add_beam(ORIGIN_X + 10.6, 0.06 + 0.24 * d)
      add_stairs2(ORIGIN_X + 13.6, 0.04 + 0.19 * d, 0.03 + 0.13 * d, tread=0.90, deck_len=1.8)

    return TerrainOutput(origin=np.array([ORIGIN_X, cy, origin_z]), geometries=geoms)


@dataclass(kw_only=True)
class UnifiedDriveCommandCfg(CommandTermCfg):
  entity_name: str = 'robot'
  resampling_time_range: tuple[float, float] = (1.5, 3.2)
  v_min_rev: float = -2.2
  v_max_fwd: float = float(WC.SPEED)
  wz_max: float = 5.0
  eval_mode: bool = False

  def build(self, env):
    return UnifiedDriveCommand(self, env)


class UnifiedDriveCommand(CommandTerm):
  """Full-envelope velocity, heading, bidirectional, brake & spin command generator."""

  cfg: UnifiedDriveCommandCfg

  def __init__(self, cfg: UnifiedDriveCommandCfg, env):
    super().__init__(cfg, env)
    self.robot = env.scene[cfg.entity_name]
    n, dev = self.num_envs, self.device
    self.vel_command_b = torch.zeros(n, 3, device=dev)
    self.heading_target = torch.zeros(n, device=dev)
    self.follow_heading = torch.ones(n, dtype=torch.bool, device=dev)
    self.spin_flag = torch.zeros(n, dtype=torch.bool, device=dev)
    self.stand_flag = torch.zeros(n, dtype=torch.bool, device=dev)
    self.yaw_rate = torch.zeros(n, device=dev)
    self.cruise = torch.zeros(n, device=dev)
    self.corridor_won = torch.zeros(n, dtype=torch.bool, device=dev)
    self.won_s = torch.zeros(n, device=dev)
    self.start_hold = torch.zeros(n, device=dev)
    self.max_dx = torch.zeros(n, device=dev)
    self.stall_s = torch.zeros(n, device=dev)
    self.ema_success = torch.full((n,), 0.35, device=dev)
    self.vx_err_sum = torch.zeros(n, device=dev)
    self.gy_abs_sum = torch.zeros(n, device=dev)
    self.ep_steps = torch.zeros(n, device=dev)
    self.metrics['vx_err'] = torch.zeros(n, device=dev)
    self.metrics['gy_abs'] = torch.zeros(n, device=dev)
    self.metrics['corridor_progress'] = torch.zeros(n, device=dev)

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_b

  def _is_flat(self, ids) -> torch.Tensor:
    return self._env.scene.terrain.terrain_types[ids] == 0

  def reset(self, env_ids):
    if env_ids is not None and len(env_ids):
      self.corridor_won[env_ids] = False
      self.won_s[env_ids] = 0.0
      self.start_hold[env_ids] = 0.0
      self.max_dx[env_ids] = 0.0
      self.stall_s[env_ids] = 0.0
      self.yaw_rate[env_ids] = 0.0
      self.vx_err_sum[env_ids] = 0.0
      self.gy_abs_sum[env_ids] = 0.0
      self.ep_steps[env_ids] = 0.0
    out = super().reset(env_ids)
    if env_ids is not None and len(env_ids) and not self.cfg.eval_mode:
      close_mask = getattr(self._env, '_close_wall_start', None)
      if close_mask is not None:
        c = close_mask[env_ids]
        if bool(c.any()):
          c_ids = env_ids[c]
          self.start_hold[c_ids] = torch.empty(len(c_ids), device=self.device).uniform_(0.7, 1.1)
          self.cruise[c_ids] = torch.empty(len(c_ids), device=self.device).uniform_(2.8, self.cfg.v_max_fwd)
          self.stand_flag[c_ids] = False
          self.follow_heading[c_ids] = True
    return out

  def _resample_command(self, env_ids):
    if len(env_ids) == 0:
      return
    dev = self.device
    m = len(env_ids)
    flat = self._is_flat(env_ids)
    u = torch.rand(m, device=dev)

    if self.cfg.eval_mode:
      # Deterministic balanced evaluation across agility speeds & obstacle speeds
      spd_flat = torch.where(u < 0.35, torch.full((m,), -1.8, device=dev),
                             torch.where(u < 0.55, torch.zeros(m, device=dev), torch.full((m,), 3.2, device=dev)))
      spd_obs = torch.full((m,), 2.8, device=dev)
      self.cruise[env_ids] = torch.where(flat, spd_flat, spd_obs)
      self.stand_flag[env_ids] = flat & (spd_flat == 0.0)
      self.spin_flag[env_ids] = False
      self.follow_heading[env_ids] = ~self.stand_flag[env_ids]
      self.heading_target[env_ids] = torch.where(flat, (u - 0.5) * 1.2, torch.zeros(m, device=dev))
      return

    # Flat agility track: full bidirectional speed, hard stops, yaw steps, pure spin
    stand_f = u < 0.14
    spin_f = (u >= 0.14) & (u < 0.28)
    rev_f = (u >= 0.28) & (u < 0.56)
    fwd_v = torch.empty(m, device=dev).uniform_(0.4, self.cfg.v_max_fwd)
    rev_v = torch.empty(m, device=dev).uniform_(self.cfg.v_min_rev, -0.35)
    flat_v = torch.where(stand_f | spin_f, torch.zeros_like(fwd_v), torch.where(rev_f, rev_v, fwd_v))
    flat_h = torch.empty(m, device=dev).uniform_(-math.pi, math.pi)
    flat_wz = torch.empty(m, device=dev).uniform_(-self.cfg.wz_max, self.cfg.wz_max)
    # Ensure meaningful spin rate when spinning
    flat_wz = torch.where(spin_f, torch.sign(flat_wz + 1e-4) * torch.empty(m, device=dev).uniform_(2.6, self.cfg.wz_max), flat_wz)

    # Obstacle & camber tracks: variable forward speeds (0.9..3.6 m/s) + 12% dead-stop brake holds
    u_obs = torch.rand(m, device=dev)
    obs_pause = u_obs < 0.12
    obs_slow = (u_obs >= 0.12) & (u_obs < 0.32)
    obs_mid = (u_obs >= 0.32) & (u_obs < 0.65)
    obs_v = torch.where(
      obs_pause, torch.zeros_like(fwd_v),
      torch.where(
        obs_slow, torch.empty(m, device=dev).uniform_(0.9, 1.7),
        torch.where(obs_mid, torch.empty(m, device=dev).uniform_(1.7, 2.9),
                    torch.empty(m, device=dev).uniform_(2.9, self.cfg.v_max_fwd)),
      ),
    )

    self.cruise[env_ids] = torch.where(flat, flat_v, obs_v)
    self.stand_flag[env_ids] = torch.where(flat, stand_f, obs_pause)
    self.spin_flag[env_ids] = torch.where(flat, spin_f, torch.zeros(m, dtype=torch.bool, device=dev))
    self.follow_heading[env_ids] = torch.where(flat, ~(stand_f | spin_f), ~obs_pause)
    self.heading_target[env_ids] = torch.where(flat, flat_h, torch.zeros(m, device=dev))
    self.vel_command_b[env_ids, 2] = torch.where(flat & spin_f, flat_wz, torch.zeros(m, device=dev))

  def _update_command(self, env_ids: torch.Tensor | None = None):
    r = self.robot.data
    env = self._env
    dt = env.step_dt if env_ids is None else 0.0
    flat = self._is_flat(torch.arange(self.num_envs, device=self.device))
    pos_rel = r.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    dx = pos_rel[:, 0]
    dy = pos_rel[:, 1]
    self.max_dx = torch.maximum(self.max_dx, dx)
    self.corridor_won |= (~flat) & (dx >= FINISH_DX)
    self.won_s = torch.where(self.corridor_won, self.won_s + dt, torch.zeros_like(self.won_s))

    # Gentle corridor-centering heading target on obstacle tracks, and tile-centering
    # guard on flat_agility so bidirectional/reverse runs stay inside the 26 x 6 m tile.
    lane_heading = (-0.30 * dy).clamp(-0.28, 0.28)
    flat_oob = flat & ((dx < 2.5) | (dx > 19.5) | (dy.abs() > 1.7))
    to_center = torch.atan2(-dy, 11.0 - dx)
    flat_heading = torch.where(flat_oob, to_center, self.heading_target)
    target_h = torch.where(flat, flat_heading, lane_heading)
    err = target_h - r.heading_w
    err = torch.atan2(err.sin(), err.cos())
    # For reverse driving on flat ground, keep heading aligned without zeroing reverse speed
    target_wz = (float(WC.GAIN) * err).clamp(-float(WC.YAW_MAX), float(WC.YAW_MAX))
    self.yaw_rate = self.yaw_rate + (target_wz - self.yaw_rate).clamp(-float(WC.YAW_ACCEL) * dt, float(WC.YAW_ACCEL) * dt)
    wz_cmd = torch.where(self.follow_heading, self.yaw_rate, self.vel_command_b[:, 2])
    wz_cmd = wz_cmd.masked_fill(self.stand_flag, 0.0)
    self.vel_command_b[:, 2] = wz_cmd.clamp(-self.cfg.wz_max, self.cfg.wz_max)

    # Smooth deceleration once corridor is completed, and dead-still pre-launch hold right before close walls
    holding = self.start_hold > 0.0
    self.start_hold = (self.start_hold - dt).clamp_min(0.0)
    v_obs = torch.where(self.corridor_won, torch.zeros_like(self.cruise), self.cruise)
    v_fwd_align = torch.where(self.cruise >= 0.0, self.cruise * err.cos().clamp_min(0.2), self.cruise * err.cos().clamp_min(0.5))
    v_cmd = torch.where(flat, torch.where(self.follow_heading, v_fwd_align, self.cruise), v_obs)
    v_cmd = v_cmd.masked_fill(self.stand_flag | self.spin_flag | holding, 0.0)
    self.vel_command_b[:, 0] = v_cmd
    self.vel_command_b[:, 1] = 0.0
    self.vel_command_b[:, 2] = self.vel_command_b[:, 2].masked_fill(holding, 0.0)

    # Track stagnation when robot should be moving forward on obstacle tracks
    stalled = (~flat) & (~self.corridor_won) & (v_cmd > 0.5) & (r.root_link_lin_vel_b[:, 0] < 0.15)
    self.stall_s = torch.where(stalled, self.stall_s + dt, torch.zeros_like(self.stall_s))

  def _update_metrics(self):
    r = self.robot.data
    err = (r.root_link_lin_vel_b[:, 0] - self.vel_command_b[:, 0]).abs()
    self.vx_err_sum += err
    self.gy_abs_sum += r.projected_gravity_b[:, 1].abs()
    self.ep_steps += 1.0
    denom = self.ep_steps.clamp_min(1.0)
    self.metrics['vx_err'] = self.vx_err_sum / denom
    self.metrics['gy_abs'] = self.gy_abs_sum / denom
    self.metrics['corridor_progress'] = (self.max_dx / FINISH_DX).clamp(0.0, 1.0)


@dataclass(kw_only=True)
class PerceptionOnlySkillCfg(CommandTermCfg):
  """Minimal perception host for Stage 2 student mode (NO jump phase machine!)."""

  entity_name: str = 'robot'
  resampling_time_range: tuple[float, float] = (1e9, 1e9)
  perception: PerceptionCfg = field(default_factory=PerceptionCfg)

  def build(self, env):
    return PerceptionOnlySkill(self, env)


class PerceptionOnlySkill(CommandTerm):
  """Maintains only Mid-360 + ToF ring-buffer map for Stage 2 Student."""

  cfg: PerceptionOnlySkillCfg

  def __init__(self, cfg: PerceptionOnlySkillCfg, env):
    super().__init__(cfg, env)
    self.robot = env.scene[cfg.entity_name]
    xs, ys = T._scan_axes()
    wheel_ids = self.robot.find_bodies(T.WHEEL_BODIES)[0]
    self.perc = PerceptionModel(env, cfg.perception, self.robot, xs, ys, wheel_ids)
    self.perc.reset(torch.arange(self.num_envs, device=self.device))

  @property
  def command(self) -> torch.Tensor:
    return torch.zeros(self.num_envs, 1, device=self.device)

  def reset(self, env_ids):
    if env_ids is not None and len(env_ids):
      self.perc.reset(env_ids)
    return super().reset(env_ids)

  def _resample_command(self, env_ids):
    pass

  def _update_command(self, env_ids: torch.Tensor | None = None):
    if env_ids is None:
      self.perc.update(self._env.step_dt)

  def _update_metrics(self):
    pass


def reset_course_pose(env, env_ids):
  """Reset robots on each track with track-appropriate yaw/lateral jitter."""
  if len(env_ids) == 0:
    return
  if not hasattr(env, '_close_wall_start'):
    env._close_wall_start = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  env._close_wall_start[env_ids] = False

  t_types = env.scene.terrain.terrain_types[env_ids]
  flat = t_types == 0
  camber = t_types == 6
  obs = (~flat) & (~camber)

  # In training, spawn 25% of wall/stair/beam envs 0.95..1.45 m before the first vertical
  # obstacle with a 0.7..1.1 s stationary brake hold (matches RMUC close-wall starts).
  is_eval = bool(getattr(env.cfg.commands['twist'], 'eval_mode', False))
  vert_obs = (t_types >= 1) & (t_types <= 4)
  if not is_eval:
    close_wall = vert_obs & (torch.rand(len(env_ids), device=env.device) < 0.25)
  else:
    close_wall = torch.zeros_like(vert_obs)
  env._close_wall_start[env_ids[close_wall]] = True
  obs_std = obs & (~close_wall)

  for mask, limits in (
    (flat, {'x': (8.0, 14.0), 'y': (-1.0, 1.0), 'z': (0.0, 0.02), 'yaw': (-math.pi, math.pi)}),
    (camber, {'x': (-0.3, 0.4), 'y': (-0.08, 0.08), 'z': (0.05, 0.08), 'yaw': (-0.10, 0.10)}),
    (close_wall, {'x': (1.55, 2.05), 'y': (-0.40, 0.40), 'z': (0.0, 0.02), 'yaw': (-0.14, 0.14)}),
    (obs_std, {'x': (-0.35, 0.35), 'y': (-0.55, 0.55), 'z': (0.0, 0.02), 'yaw': (-0.16, 0.16)}),
  ):
    ids = env_ids[mask]
    if len(ids):
      mdp.reset_root_state_uniform(env, ids, pose_range=limits, velocity_range={})
  if hasattr(env, '_ovt_steps'):
    env._ovt_steps[env_ids] = 0.0


def corridor_done(env) -> torch.Tensor:
  """Successful time-out once an obstacle track is cleared and robot brakes cleanly."""
  tw: UnifiedDriveCommand = env.command_manager.get_term('twist')
  return tw.won_s >= 1.5


def stalled_out(env) -> torch.Tensor:
  """True failure termination when a robot stalls in front of an obstacle for >= 3.5 s."""
  tw: UnifiedDriveCommand = env.command_manager.get_term('twist')
  return tw.stall_s >= 3.5


def update_ema_curriculum(env, env_ids) -> None:
  """Official AME-2 Sec IV-D3 EMA-gated terrain curriculum with random-level replay."""
  if len(env_ids) == 0:
    return
  tw: UnifiedDriveCommand = env.command_manager.get_term('twist')
  terrain = env.scene.terrain
  ep_len = env.episode_length_buf[env_ids]
  valid = ep_len > 10
  ids = env_ids[valid]
  if len(ids) == 0:
    return
  flat = terrain.terrain_types[ids] == 0
  camber = terrain.terrain_types[ids] == 6
  overturn = env.termination_manager.get_term('overturn')[ids]
  stalled_t = (
    env.termination_manager.get_term('stalled_out')[ids]
    if 'stalled_out' in env.termination_manager.active_terms
    else torch.zeros_like(overturn)
  )

  # Success criteria: obstacle tracks clear >= 75%; camber also levels roll (<6 deg); flat tracks speed
  progress = (tw.max_dx[ids] / FINISH_DX).clamp(0.0, 1.0)
  obs_won = (~overturn) & (~stalled_t) & (progress >= 0.75)
  camber_won = obs_won & (tw.metrics['gy_abs'][ids] < 0.10)
  flat_won = (~overturn) & (tw.metrics['vx_err'][ids] < 0.65)
  won = torch.where(flat, flat_won, torch.where(camber, camber_won, obs_won))
  tw.ema_success[ids] = 0.80 * tw.ema_success[ids] + 0.20 * won.float()

  promote = won & (tw.ema_success[ids] > 0.55)
  demote = overturn | stalled_t | ((~flat) & (progress < 0.30))
  levels = terrain.terrain_levels[ids].clone()
  at_top = promote & (levels >= NUM_ROWS - 1)
  levels = (levels + promote.long() - demote.long()).clamp(0, NUM_ROWS - 1)
  if bool(at_top.any()):
    # Official AME-2: once passing top level, replay random difficulty to prevent forgetting
    levels[at_top] = torch.randint(0, NUM_ROWS, (int(at_top.sum()),), device=levels.device)
  terrain.terrain_levels[ids] = levels
  terrain.env_origins[ids] = terrain.terrain_origins[levels, terrain.terrain_types[ids]]
  return {'mean_level': terrain.terrain_levels.float().mean()}


class CourseTracker:
  """Per-step physical state & 4-head decomposed reward calculator (vel, task, balance, smooth).

  Zero hand-crafted jump phase machine: posture/airborne penalties are gated purely
  by local ground-truth terrain roughness (official AME-2 Sec IV-D1 terrain-aware shaping).
  """

  def __init__(self, env):
    self.e = env
    n, dev = env.num_envs, env.device
    self.prev_action = torch.zeros(n, 6, device=dev)
    self.prev2_action = torch.zeros(n, 6, device=dev)
    self.prev_x = torch.zeros(n, device=dev)
    self.prev_vz = torch.zeros(n, device=dev)
    self.air_time = torch.zeros(n, device=dev)
    self.won_paid = torch.zeros(n, dtype=torch.bool, device=dev)
    self.reset(torch.arange(n, device=dev))

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = torch.arange(self.e.num_envs, device=self.e.device)
    if len(env_ids) == 0:
      return
    self.prev_action[env_ids] = 0.0
    self.prev2_action[env_ids] = 0.0
    self.prev_x[env_ids] = self.e.scene['robot'].data.root_link_pos_w[env_ids, 0] - self.e.scene.env_origins[env_ids, 0]
    self.prev_vz[env_ids] = 0.0
    self.air_time[env_ids] = 0.0
    self.won_paid[env_ids] = False

  def step_rewards(
    self,
    ground_z: torch.Tensor,
    roughness: torch.Tensor,
    overturn: torch.Tensor,
    nan_term: torch.Tensor,
    done: torch.Tensor | None = None,
    gt_map: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Compute [N, 4] rewards for heads (vel, task, balance, smooth)."""
    e = self.e
    r = e.scene['robot'].data
    dt = e.step_dt
    tw: UnifiedDriveCommand = e.command_manager.get_term('twist')
    hips, _, wheel_geoms = R.refs(e)

    v_cmd = tw.vel_command_b[:, 0]
    wz_cmd = tw.vel_command_b[:, 2]
    vx = r.root_link_lin_vel_b[:, 0]
    vy = r.root_link_lin_vel_b[:, 1]
    vz = r.root_link_lin_vel_w[:, 2]
    wx, wy, wz = r.root_link_ang_vel_b.unbind(dim=-1)
    gx, gy, gz = r.projected_gravity_b.unbind(dim=-1)
    up = -gz

    wc = (e.scene['wheel_contact'].data.found.reshape(e.num_envs, 2) > 0)
    wheel_air = ~wc.any(dim=1)
    self.air_time = torch.where(wheel_air, self.air_time + dt, torch.zeros_like(self.air_time))
    body_hits = (e.scene['body_contact'].data.found.reshape(e.num_envs, -1) > 0).float().sum(dim=1)

    flat_ground = (roughness < 0.055).float()
    rough_terrain = 1.0 - flat_ground
    is_flat_track_b = e.scene.terrain.terrain_types == 0
    is_flat_track = is_flat_track_b.float()

    # Pure-geometry terrain classifiers directly from exact 2-layer GT elevation map:
    # - lat_slope separates sustained camber slopes from level ground
    # - step_dz / overhang separates vertical walls, stairs, and narrow beams from smooth ramps!
    if gt_map is not None:
      lat_slope = (gt_map[:, 0, 6, 4:9].mean(dim=1) - gt_map[:, 0, 2, 4:9].mean(dim=1)).abs() / 0.4
      level_ground = ((roughness < 0.055) & (lat_slope < 0.06)).float()
      ahead_hi = gt_map[:, 0, 2:7, 6:16]
      ahead_lo = gt_map[:, 1, 2:7, 6:16]
      step_dz = (ahead_hi[:, :, 1:] - ahead_hi[:, :, :-1]).amax(dim=(1, 2)).clamp(min=0.0)
      overhang_ahead = (ahead_hi - ahead_lo).amax(dim=(1, 2)).clamp(min=0.0)
      h_ahead = ahead_hi.amax(dim=(1, 2)).clamp(min=0.0)
      near_jump = (((step_dz > 0.14) & (step_dz < 0.46)) | (overhang_ahead > 0.05)) & (~is_flat_track_b) & (~tw.corridor_won) & (v_cmd > 0.3)
    else:
      lat_slope = torch.zeros_like(roughness)
      level_ground = flat_ground
      h_ahead = torch.zeros_like(roughness)
      near_jump = torch.zeros_like(is_flat_track_b)

    w_pos = r.geom_pos_w[:, wheel_geoms]

    # ---- Head 0: Velocity & Yaw Tracking (crisp 3.6 m/s forward, reverse, braking, spin) ----
    vx_std = 0.20 + 0.10 * v_cmd.abs()
    r_vx = 2.6 * torch.exp(-((vx - v_cmd) / vx_std).square()) - 0.45 * (vx - v_cmd).square().clamp(max=6.0)
    r_wz = 1.5 * torch.exp(-((wz - wz_cmd).square()) / 0.45) - 0.12 * (wz - wz_cmd).square().clamp(max=9.0)
    r_vy = -0.60 * vy.square().clamp(max=4.0)
    standing = (v_cmd.abs() < 0.05) & (wz_cmd.abs() < 0.10)
    r_stand = standing.float() * (
      1.6 * torch.exp(-(vx.square() + vy.square()) / 0.02)
      - 2.5 * (vx.square() + vy.square()).clamp(max=4.0)
    )
    head_vel = r_vx + r_wz + r_vy + r_stand

    # ---- Head 1: Continuous Traversal Progress & Pure-Geometry Wheel-Clearance Jump Shaping ----
    cur_x = r.root_link_pos_w[:, 0] - e.scene.env_origins[:, 0]
    prog_v = ((cur_x - self.prev_x) / dt).clamp(-0.8, 4.2)
    if done is not None:
      prog_v = prog_v.masked_fill(done.bool(), 0.0)
    self.prev_x = cur_x.detach().clone()
    r_prog = (1.0 - is_flat_track) * (~tw.corridor_won).float() * 1.15 * prog_v
    r_obs_cross = (1.0 - is_flat_track) * rough_terrain * (prog_v.clamp(min=0.0) * 0.65)
    # Pure geometric wheel-clearance & upward-launch shaping when facing vertical wall/beam (zero phase machine!)
    wheel_bottom = torch.minimum(w_pos[:, 0, 2], w_pos[:, 1, 2]) - ground_z - 0.058
    need_clear = (h_ahead + 0.05).clamp(min=0.14, max=0.52)
    clear_frac = (wheel_bottom / need_clear).clamp(0.0, 1.2)
    r_clear = near_jump.float() * (vx > 0.25).float() * (
      2.6 * clear_frac
      + 1.1 * (vz.clamp(0.0, 3.2) / 2.5) * (wheel_bottom < need_clear).float()
      + 0.8 * wheel_air.float() * (wheel_bottom > 0.10).float()
    )
    just_won = tw.corridor_won & (~self.won_paid)
    self.won_paid |= just_won
    r_finish = 100.0 * just_won.float()  # * dt = +2.0 one-shot corridor finish bonus
    stalled = tw.stall_s > 0.35
    r_stall = -2.5 * stalled.float()
    r_alive = 0.40 * ((up > 0.85) & (~stalled)).float()
    stalled_term = (
      e.termination_manager.get_term('stalled_out')
      if 'stalled_out' in e.termination_manager.active_terms
      else torch.zeros_like(overturn)
    )
    bad_term = (overturn | nan_term | stalled_term).float()
    head_task = r_prog + r_obs_cross + r_clear + r_finish + r_stall + r_alive

    # ---- Head 2: Chassis Balance, Multi-Scale Camber Roll Leveling (<1.5 deg) & Posture ----
    # Multi-scale roll leveling active whenever grounded: pulls 18 deg -> 4 deg -> <1.5 deg!
    r_roll = (~wheel_air).float() * (
      1.80 * torch.exp(-(gy / 0.25).square())
      + 2.20 * torch.exp(-(gy / 0.07).square())
      + 1.60 * torch.exp(-(gy / 0.025).square())
      - 20.0 * gy.square().clamp(max=0.5)
      - 2.80 * gy.abs()
    ) - wheel_air.float() * (6.0 * gy.square())
    pitch_scale = torch.where(near_jump | wheel_air, torch.full_like(up, 0.25), torch.ones_like(up))
    r_pitch = -pitch_scale * (8.5 * gx.square())
    r_ang_xy = -torch.where(near_jump | wheel_air, torch.full_like(up, 0.03), torch.full_like(up, 0.12)) * (wx.square() + wy.square()).clamp(max=25.0)
    base_h = (r.root_link_pos_w[:, 2] - ground_z).clamp(-0.2, 1.2)
    # Slightly lower height target (0.24 m) on steep camber so downhill leg has full extension margin!
    h_tgt = torch.where(lat_slope > 0.06, torch.full_like(base_h, 0.24), torch.full_like(base_h, 0.28))
    height_gate = flat_ground * (~near_jump).float()
    r_height = height_gate * (0.85 * torch.exp(-((base_h - h_tgt) / 0.035).square()) - 14.0 * (base_h - h_tgt).square().clamp(max=0.10))
    r_unreq_air = -1.8 * height_gate * (self.air_time > 0.12).float()
    # Vertical bounce damping & dual-wheel planting on flat/deck cruising (eliminates landing hop & one-wheel skim!)
    r_vz_damp = -1.8 * height_gate * vz.square().clamp(max=4.0)
    r_plant = -1.2 * height_gate * (~wc.all(dim=1)).float()
    # Flat-ground leg symmetry (released on rough obstacles, vertical jumps, AND lateral camber slopes!)
    w_delta_w = w_pos[:, 0] - w_pos[:, 1]
    from mjlab.utils.lab_api.math import quat_apply_inverse
    w_delta_b = quat_apply_inverse(r.root_link_quat_w, w_delta_w)
    r_sym = -1.0 * level_ground * (~near_jump).float() * (~wheel_air).float() * (
      ((w_delta_b[:, 0].abs() - 0.025).clamp(min=0.0) / 0.08)
      + ((w_delta_b[:, 2].abs() - 0.012).clamp(min=0.0) / 0.045)
    )
    r_body = -2.2 * body_hits
    head_balance = r_roll + r_pitch + r_ang_xy + r_height + r_unreq_air + r_vz_damp + r_plant + r_sym + r_body

    # ---- Head 3: Smoothness, Soft Landings & Actuator Efficiency (relaxed during jumps!) ----
    act = e.action_manager.action.clamp(-1.5, 1.5)
    d1 = (act - self.prev_action).square().sum(dim=-1)
    d2 = (act - 2.0 * self.prev_action + self.prev2_action).square().sum(dim=-1)
    tau_leg = r.actuator_force[:, :4].square().sum(dim=-1)
    qd_leg = r.joint_vel[:, hips].square().sum(dim=-1)
    az = ((vz - self.prev_vz) / dt).abs()
    self.prev_vz = vz.detach().clone()
    smooth_scale = torch.where(near_jump | wheel_air, torch.full_like(up, 0.20), torch.ones_like(up))
    r_impact = -0.015 * (~wheel_air).float() * (az - 14.0).clamp(min=0.0)
    head_smooth = smooth_scale * (-0.020 * d1 - 0.008 * d2 - 1.5e-5 * tau_leg - 2.0e-4 * qd_leg) + r_impact

    self.prev2_action = self.prev_action.clone()
    self.prev_action = act.detach().clone()

    # Mask continuous post-reset rewards on done envs and apply crisp terminal penalty
    if done is not None:
      alive_mask = (~done.bool()).float()
      head_vel = head_vel * alive_mask
      head_task = head_task * alive_mask - 200.0 * bad_term
      head_balance = head_balance * alive_mask - 120.0 * (overturn | nan_term).float()
      head_smooth = head_smooth * alive_mask
    else:
      head_task = head_task - 200.0 * bad_term
      head_balance = head_balance - 120.0 * (overturn | nan_term).float()

    # Scale per step dt so return magnitudes stay clean and invariant to dt
    return torch.stack((head_vel, head_task, head_balance, head_smooth), dim=-1) * dt


def apply_teacher_map_noise(
  gt_map: torch.Tensor,
  progress_frac: float,
  max_noise_z: float = 0.015,
  max_bias_z: float = 0.015,
) -> torch.Tensor:
  """Official AME-2 Sec IV-D3 perception noise curriculum over first 20% iters."""
  scale = min(1.0, max(0.0, progress_frac / 0.20))
  if scale <= 0.0:
    return gt_map
  out = gt_map.clone()
  n = out.shape[0]
  bias = (torch.rand(n, 1, 1, 1, device=out.device) * 2.0 - 1.0) * (max_bias_z * scale)
  jitter = (torch.rand(n, 1, 9, 25, device=out.device) * 2.0 - 1.0) * (max_noise_z * scale)
  out[:, 0:2] = (out[:, 0:2] + bias + jitter).clamp(-AT.MAP_CLIP, AT.MAP_CLIP)
  return out


def config(
  mode: str,
  num_envs: int,
  seed: int,
  *,
  eval_mode: bool = False,
  max_init_level: int = 1,
) -> ManagerBasedRlEnvCfg:
  """Build the unified AME-2 curriculum environment config.

  Args:
    mode: 'teacher' (fast GT scans only, zero real sensors) or
          'student' (adds Mid-360 + ToF sensors alongside GT scans for Teacher/Critic).
  """
  if mode not in ('teacher', 'student'):
    raise ValueError(f"mode must be 'teacher' or 'student', got {mode!r}")
  os.environ['WL_CONTINUOUS_HIPS'] = '1'
  os.environ['WL_ITER_OFFSET'] = '0'

  robot_cfg = T._robot()
  orig_spec_fn = robot_cfg.spec_fn

  def _spec_fn():
    spec = orig_spec_fn()
    body = spec.body('base_link')
    if not any(s.name == 'up_scan' for s in body.sites):
      body.add_site(name='up_scan', pos=(T.SCAN_SITE[0], T.SCAN_SITE[1], -0.24))
    if mode == 'student':
      if not any(s.name == 'mid360' for s in body.sites):
        body.add_site(name='mid360', pos=(0.14, -0.145, 0.14), euler=(math.pi / 4.0, 0.0, 0.0))
      if not any(s.name == 'tof' for s in body.sites):
        body.add_site(name='tof', pos=(0.24, 0.0, 0.08), euler=(0.0, 0.25, 0.0))
    return spec

  robot_cfg.spec_fn = _spec_fn

  fwd_scan = RayCastSensorCfg(
    name='fwd_scan',
    frame=ObjRef(type='site', name='fwd_scan', entity='robot'),
    pattern=GridPatternCfg(size=T.SCAN_SIZE, resolution=T.SCAN_RES, direction=(0.0, 0.0, -1.0)),
    ray_alignment='yaw', max_distance=T.SCAN_MAX,
    exclude_parent_body=True, include_geom_groups=(0,),
  )
  up_scan = RayCastSensorCfg(
    name='up_scan',
    frame=ObjRef(type='site', name='up_scan', entity='robot'),
    pattern=GridPatternCfg(size=T.SCAN_SIZE, resolution=T.SCAN_RES, direction=(0.0, 0.0, 1.0)),
    ray_alignment='yaw', max_distance=1.0,
    exclude_parent_body=True, include_geom_groups=(0,),
  )
  wheel_contact = ContactSensorCfg(
    name='wheel_contact',
    primary=ContactMatch(mode='body', pattern=T.WHEEL_BODIES, entity='robot'),
    secondary=ContactMatch(mode='body', pattern='terrain'),
    fields=('found',), reduce='none', num_slots=1,
  )
  body_contact = ContactSensorCfg(
    name='body_contact',
    primary=ContactMatch(mode='body', pattern=T.NON_WHEEL_BODIES, entity='robot'),
    secondary=ContactMatch(mode='body', pattern='terrain'),
    fields=('found',), reduce='none', num_slots=1,
  )
  sensors = [fwd_scan, up_scan, wheel_contact, body_contact]

  if mode == 'student':
    sensors.extend([
      RayCastSensorCfg(
        name='mid360',
        frame=ObjRef(type='site', name='mid360', entity='robot'),
        pattern=Mid360PatternCfg(rays=512),
        ray_alignment='base', max_distance=8.0,
        exclude_parent_body=False, include_geom_groups=(0, 3),
      ),
      RayCastSensorCfg(
        name='tof',
        frame=ObjRef(type='site', name='tof', entity='robot'),
        pattern=ToFPatternCfg(),
        ray_alignment='base', max_distance=3.5,
        exclude_parent_body=False, include_geom_groups=(0, 3),
      ),
    ])

  sub_terrains = {
    name: CourseTrackCfg(kind=i, proportion=1.0 / NUM_TRACKS)
    for i, name in enumerate(TRACK_NAMES)
  }
  gen = TerrainGeneratorCfg(
    size=(TILE_X, TILE_Y),
    border_width=2.0,
    num_rows=NUM_ROWS,
    num_cols=NUM_TRACKS,
    curriculum=True,
    sub_terrains=sub_terrains,
    add_lights=False,
  )

  # Dummy minimal actor obs group for mjlab manager (actual structured tensors extracted explicitly)
  dummy_obs = ObservationGroupCfg(
    terms={'base_ang_vel': ObservationTermCfg(func=T.envs_mdp.base_ang_vel)},
    concatenate_terms=True, enable_corruption=False,
  )
  observations = {'actor': dummy_obs}
  commands = {
    'twist': UnifiedDriveCommandCfg(eval_mode=eval_mode),
  }
  if mode == 'student':
    commands['skill'] = PerceptionOnlySkillCfg()
    observations.update(ST.student_groups())

  events = {
    'reset_base': EventTermCfg(func=reset_course_pose, mode='reset', params={}),
    'wheel_friction': EventTermCfg(
      mode='startup', func=T.dr.geom_friction,
      params={'asset_cfg': T.SceneEntityCfg('robot', geom_names=T.WHEEL_GEOMS), 'operation': 'abs',
              'ranges': (0.5, 1.25), 'shared_random': True},
    ),
    'base_mass': EventTermCfg(
      mode='startup', func=T.dr.pseudo_inertia,
      params={'asset_cfg': T.SceneEntityCfg('robot', body_names=('base_link',)),
              'alpha_range': (0.5 * math.log(0.85), 0.5 * math.log(1.15))},
    ),
    'base_com': EventTermCfg(
      mode='startup', func=T.dr.body_com_offset,
      params={'asset_cfg': T.SceneEntityCfg('robot', body_names=('base_link',)), 'operation': 'add',
              'ranges': {0: (-0.02, 0.02), 1: (-0.015, 0.015), 2: (-0.02, 0.02)}},
    ),
    'leg_pd': EventTermCfg(
      mode='startup', func=T.dr.pd_gains,
      params={'asset_cfg': T.SceneEntityCfg('robot'),
              'kp_range': (0.85, 1.15), 'kd_range': (0.8, 1.2), 'operation': 'scale'},
    ),
    'encoder_bias': EventTermCfg(
      mode='startup', func=T.dr.encoder_bias,
      params={'asset_cfg': T.SceneEntityCfg('robot', joint_names=T.LEG_JOINTS), 'bias_range': (-0.01, 0.01)},
    ),
  }
  if not eval_mode:
    events['push_robot'] = EventTermCfg(
      func=mdp.push_by_setting_velocity, mode='interval', interval_range_s=(3.5, 6.5),
      params={'velocity_range': {'x': (-0.4, 0.4), 'y': (-0.3, 0.3), 'yaw': (-0.5, 0.5)}},
    )

  terminations = {
    'time_out': TerminationTermCfg(func=T.envs_mdp.time_out, time_out=True),
    'overturn': TerminationTermCfg(func=T.sustained_overturn, params={'up_threshold': 0.25, 'sustain_s': 0.35}),
    'nan': TerminationTermCfg(func=T.envs_mdp.nan_detection),
    'out_of_terrain_bounds': TerminationTermCfg(func=T.mdp.out_of_terrain_bounds, time_out=True),
  }
  if not eval_mode:
    terminations['corridor_done'] = TerminationTermCfg(func=corridor_done, time_out=True)
    terminations['stalled_out'] = TerminationTermCfg(func=stalled_out, time_out=False)

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(
        terrain_type='generator',
        terrain_generator=gen,
        max_init_terrain_level=max_init_level,
      ),
      entities={'robot': robot_cfg},
      sensors=tuple(sensors),
      num_envs=num_envs,
      extent=2.0,
    ),
    observations=observations,
    actions={
      'leg_pos': R.RightHipCfg(entity_name='robot', actuator_names=T.LEG_JOINTS, scale=WC.HIP_SCALE),
      'wheel_vel': T.JointVelocityActionCfg(
        entity_name='robot', actuator_names=T.WHEEL_JOINTS,
        scale={'Left_Wheel_joint': WC.WHEEL_SCALE, 'Right_Wheel_joint': -WC.WHEEL_SCALE},
      ),
    },
    commands=commands,
    events=events,
    rewards={},
    terminations=terminations,
    curriculum={} if eval_mode else {'course': T.CurriculumTermCfg(func=update_ema_curriculum)},
    decimation=8,
    episode_length_s=15.0,
    sim=T.SimulationCfg(
      mujoco=T.MujocoCfg(
        timestep=0.0025, iterations=20, ls_iterations=10,
        integrator='implicitfast', gravity=(0.0, 0.0, -T.G),
      ),
      njmax=600, nconmax=128,
    ),
    seed=seed,
  )
  if mode == 'student':
    # Ensure continuous-hip periodic leg observation matches WC.install_interface
    cfg.observations['student_prop'].terms['leg_pos'].func = WC.periodic_joint_pos
  return cfg
