"""Real RMUC2027 field vectorized training environment for official AME-2 Stages 1 & 2.

Exposes both the Stage 1 privileged ground-truth-map Teacher and the Stage 2
deployable online-mapping Student directly to the real RMUC2027 field mesh
(``FieldTerrainCfg``: ``practice_solids()`` + ``rmuc2027_roads.npz``, or full
CAD when ``WL_FIELD_DIR`` is set), using the exact same observation contract,
4-head decomposed AME-2 reward heads (vel, task, balance, smooth), and pure
geometry jump shaping (zero hand-crafted jump FSM) as ``wheelleg.ame2_course``.

Episode mix across the real 28 m x 16 m RMUC2027 arena:
  - ~72% Structured real-RMUC traversal corridors mirrored on both Red (+1)
    and Blue (-1) halves (26 corridors):
      * All 6 official RMUC traversal routes (road_lip, highland_lip, ripples,
        ramp_up, ramp_down, flat) with broad position/yaw/speed/start-hold DR
      * Real RMUC fortress two-step stairs, open-underside hurdle beam lanes
        (both directions), highland back ramp, highland drop, road drop-back,
        and reverse corrugations
  - ~28% Whole-field free-roaming navigation spawned across ray-verified
    navigable cells throughout the entire 28 m x 16 m arena, with agile turns,
    reverse driving, hard braking, spin, and automatic wall/pillar-avoidance
    steering so the robot traverses anywhere on the RMUC field unobstructed.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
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
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from wheelleg import ame2_course as AC, ame2_teacher as AT, env as T, field as F, righting as R, student as ST, wall_course as WC
from wheelleg.perception import Mid360PatternCfg, ToFPatternCfg


@dataclass(frozen=True)
class RMUCCorridor:
  name: str
  x: float
  y: float
  yaw_deg: float
  gate: float
  finish: float
  hold: float
  weight: int = 1
  max_oblique_deg: float = 28.0
  max_lat_jitter: float = 0.32


# Base half-field corridors (automatically mirrored to side=+1 and side=-1 -> 36 corridors)
RMUC_BASE_CORRIDORS: tuple[RMUCCorridor, ...] = (
  # 6 official RMUC evaluation routes (higher weights on challenging vertical/ramp/ripple routes)
  RMUCCorridor('road_lip', -9.78, -2.83, -89.0, 0.945, 3.55, 0.50, weight=6, max_oblique_deg=10.0, max_lat_jitter=0.14),
  RMUCCorridor('highland_lip', -4.14, 3.79, -40.0, 1.345, 3.80, 0.50, weight=6, max_oblique_deg=28.0, max_lat_jitter=0.32),
  RMUCCorridor('ripples', -9.65, -6.60, 0.0, 3.43, 5.20, 0.30, weight=3, max_oblique_deg=16.0, max_lat_jitter=0.28),
  RMUCCorridor('ramp_up', -6.00, -4.45, 180.0, 2.30, 3.55, 0.30, weight=4, max_oblique_deg=16.0, max_lat_jitter=0.24),
  RMUCCorridor('ramp_down', -9.10, -4.45, 0.0, 2.55, 4.50, 0.30, weight=1, max_oblique_deg=16.0, max_lat_jitter=0.24),
  RMUCCorridor('flat', -10.00, -2.00, 0.0, 3.60, 5.50, 0.24, weight=1, max_oblique_deg=30.0, max_lat_jitter=0.45),
  # User-identified & full-arena highland flank walls, angled corners & oblique fortress approaches
  RMUCCorridor('highland_sw_wall', -5.65, -2.35, 6.0, 2.10, 4.20, 0.45, weight=6, max_oblique_deg=20.0, max_lat_jitter=0.35),
  RMUCCorridor('highland_sw_diag', -5.60, -3.55, 38.0, 2.15, 4.20, 0.45, weight=5, max_oblique_deg=24.0, max_lat_jitter=0.30),
  RMUCCorridor('highland_nw_flank', -5.65, 2.45, 0.0, 2.10, 4.20, 0.45, weight=4, max_oblique_deg=28.0, max_lat_jitter=0.38),
  RMUCCorridor('fortress_obl_s', -6.00, -1.25, 18.0, 2.30, 4.20, 0.35, weight=3, max_oblique_deg=24.0, max_lat_jitter=0.30),
  RMUCCorridor('fortress_obl_n', -6.00, 1.25, -18.0, 2.30, 4.20, 0.35, weight=3, max_oblique_deg=24.0, max_lat_jitter=0.30),
  # Additional real RMUC field obstacles & bidirectional transitions
  RMUCCorridor('fortress_stairs', -6.20, 0.00, 0.0, 2.40, 4.20, 0.30, weight=3, max_oblique_deg=22.0, max_lat_jitter=0.30),
  RMUCCorridor('beam_lane_fwd', -1.10, -6.88, 0.0, 1.40, 3.20, 0.30, weight=2, max_oblique_deg=12.0, max_lat_jitter=0.16),
  RMUCCorridor('beam_lane_rev', 1.50, -6.88, 180.0, 1.60, 3.40, 0.30, weight=1, max_oblique_deg=12.0, max_lat_jitter=0.16),
  RMUCCorridor('highland_back_ramp', 0.50, 6.20, -90.0, 1.60, 3.40, 0.30, weight=2, max_oblique_deg=20.0, max_lat_jitter=0.30),
  RMUCCorridor('highland_drop_south', -2.80, 2.80, -135.0, 1.80, 3.60, 0.30, weight=1, max_oblique_deg=24.0, max_lat_jitter=0.28),
  RMUCCorridor('road_lip_rev', -9.78, -5.00, 90.0, 1.60, 3.40, 0.30, weight=1, max_oblique_deg=10.0, max_lat_jitter=0.14),
  RMUCCorridor('ripples_rev', -4.80, -6.60, 180.0, 3.20, 4.80, 0.30, weight=1, max_oblique_deg=16.0, max_lat_jitter=0.28),
)

ROAM_FRAC = 0.25


def _probe_rmuc_geometry(env):
  """Ray-probe exact collision surfaces, 2D height lookup grid, and safe distance ranges once."""
  m = copy.copy(env.sim.mj_model)
  m.geom_rgba[m.geom_group == 3, 3] = 1.0
  d = mujoco.MjData(m)
  d.qpos[:3] = [-10.0, -2.0, 6.0]
  mujoco.mj_forward(m, d)
  mask = np.eye(6, dtype=np.uint8)[3]
  hit = np.zeros(1, np.int32)
  down = np.array([0.0, 0.0, -1.0])

  def ray_z(x: float, y: float) -> float:
    dist = mujoco.mj_ray(m, d, np.array([x, y, 4.0]), down, mask, True, -1, hit)
    return float(4.0 - dist) if dist >= 0.0 else float('nan')

  # 0. Dense 0.10 m 2D surface height grid over X in [-14, 14], Y in [-8, 8] for fast spawn-z lookup
  gx = np.arange(-14.0, 14.001, 0.10)
  gy = np.arange(-8.0, 8.001, 0.10)
  z_grid = np.zeros((len(gy), len(gx)), dtype=np.float32)
  for iy, yv in enumerate(gy):
    for ix, xv in enumerate(gx):
      zv = ray_z(float(xv), float(yv))
      z_grid[iy, ix] = zv if math.isfinite(zv) else -0.08

  # 1. Exact mirrored corridors (36 entries) with ray-verified safe [ds_min, ds_max] distance ranges
  c_xy, c_yaw, c_z0, c_gate, c_fin, c_hold, c_weights = [], [], [], [], [], [], []
  c_ds_min, c_ds_max, c_max_obl, c_max_lat = [], [], [], []
  for side in (1.0, -1.0):
    for c in RMUC_BASE_CORRIDORS:
      ox, oy = c.x * side, c.y * side
      yaw = math.radians(c.yaw_deg) + (math.pi if side < 0.0 else 0.0)
      yaw = math.atan2(math.sin(yaw), math.cos(yaw))
      ux, uy = math.cos(yaw), math.sin(yaw)
      z_surf = ray_z(ox, oy)
      z_ref = z_surf if math.isfinite(z_surf) else -0.05
      z0 = max(0.24, z_ref + 0.30)

      # Probe safe backward run-up (up to -1.35 m) and close-to-obstacle advance (up to +1.10 m)
      # keeping >= 0.50 m clearance from any >0.10 m vertical lip and staying strictly inside arena
      ds_min = 0.0
      for ds in np.arange(-0.05, -1.36, -0.05):
        px, py = ox + ds * ux, oy + ds * uy
        if abs(px) > 12.6 or abs(py) > 7.1:
          break
        zp = ray_z(px, py)
        # Also verify 0.35 m behind and +-0.22 m laterally so wheels never spawn on a curb/wall
        nbr = [
          ray_z(px - 0.30 * ux, py - 0.30 * uy),
          ray_z(px - 0.22 * uy, py + 0.22 * ux),
          ray_z(px + 0.22 * uy, py - 0.22 * ux),
        ]
        if (not math.isfinite(zp)) or abs(zp - z_ref) > 0.065 or any((not math.isfinite(q)) or abs(q - z_ref) > 0.09 for q in nbr):
          break
        ds_min = float(ds)

      ds_max = 0.0
      for ds in np.arange(0.05, 1.15, 0.05):
        px, py = ox + ds * ux, oy + ds * uy
        if abs(px) > 12.6 or abs(py) > 7.1:
          break
        zp = ray_z(px, py)
        # Require at least 0.50 m ahead clear of vertical steps so robot doesn't spawn embedded in wall
        ahead1 = ray_z(px + 0.30 * ux, py + 0.30 * uy)
        ahead2 = ray_z(px + 0.50 * ux, py + 0.50 * uy)
        if (not math.isfinite(zp)) or abs(zp - z_ref) > 0.065:
          break
        if (not math.isfinite(ahead1)) or abs(ahead1 - z_ref) > 0.09 or (not math.isfinite(ahead2)) or abs(ahead2 - z_ref) > 0.11:
          break
        ds_max = float(ds)

      c_xy.append((ox, oy))
      c_yaw.append(yaw)
      c_z0.append(z0)
      c_gate.append(c.gate)
      c_fin.append(c.finish)
      c_hold.append(c.hold)
      c_weights.append(float(c.weight))
      c_ds_min.append(ds_min)
      c_ds_max.append(ds_max)
      c_max_obl.append(math.radians(c.max_oblique_deg))
      c_max_lat.append(c.max_lat_jitter)

  # 2. Ray-verified navigable free-roam spawn pool across the entire 28m x 16m arena
  free_spawns = []
  for x in np.arange(-12.0, 12.01, 0.75):
    for y in np.arange(-6.8, 6.81, 0.75):
      # Keep clear of the impassable 0.75 m central pillar
      if abs(x) < 1.35 and abs(y) < 1.35:
        continue
      z0 = ray_z(float(x), float(y))
      if not math.isfinite(z0) or z0 > 0.42 or z0 < -0.35:
        continue
      # Require locally spawnable 0.40 m footprint (no vertical wall/post directly inside wheels)
      nbrs = [ray_z(float(x + dx), float(y + dy)) for dx, dy in ((0.35, 0.0), (-0.35, 0.0), (0.0, 0.35), (0.0, -0.35))]
      if any(not math.isfinite(z) or abs(z - z0) > 0.12 for z in nbrs):
        continue
      free_spawns.append((float(x), float(y), max(0.24, z0 + 0.30)))

  if not free_spawns:
    free_spawns = [(-10.0, -2.0, 0.36), (10.0, 2.0, 0.36)]

  dev = env.device
  ten = lambda arr: torch.tensor(np.asarray(arr, dtype=np.float32), device=dev)
  probs = np.asarray(c_weights, dtype=np.float32)
  probs /= probs.sum()
  return {
    'c_xy': ten(c_xy),
    'c_yaw': ten(c_yaw),
    'c_z0': ten(c_z0),
    'c_gate': ten(c_gate),
    'c_fin': ten(c_fin),
    'c_hold': ten(c_hold),
    'c_ds_min': ten(c_ds_min),
    'c_ds_max': ten(c_ds_max),
    'c_max_obl': ten(c_max_obl),
    'c_max_lat': ten(c_max_lat),
    'c_probs': torch.tensor(probs, dtype=torch.float32, device=dev),
    'free_spawns': ten(free_spawns),
    'z_grid': torch.tensor(z_grid, dtype=torch.float32, device=dev),
  }


def _lookup_grid_z(geom: dict[str, torch.Tensor], xy: torch.Tensor) -> torch.Tensor:
  """Fast O(1) GPU lookup of compiled field surface elevation at world (x, y)."""
  grid = geom['z_grid']
  ix = ((xy[:, 0] + 14.0) * 10.0).round().long().clamp(0, grid.shape[1] - 1)
  iy = ((xy[:, 1] + 8.0) * 10.0).round().long().clamp(0, grid.shape[0] - 1)
  return grid[iy, ix]


def _euler_zyx_to_quat(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """Convert batched ZYX Euler angles (rad) to MuJoCo (w, x, y, z) quaternions."""
  cr, sr = (0.5 * roll).cos(), (0.5 * roll).sin()
  cp, sp = (0.5 * pitch).cos(), (0.5 * pitch).sin()
  cy, sy = (0.5 * yaw).cos(), (0.5 * yaw).sin()
  w = cr * cp * cy + sr * sp * sy
  x = sr * cp * cy - cr * sp * sy
  y = cr * sp * cy + sr * cp * sy
  z = cr * cp * sy - sr * sp * cy
  return torch.stack((w, x, y, z), dim=-1)


def _ensure_rmuc_geom(env) -> dict[str, torch.Tensor]:
  geom = getattr(env, '_rmuc_geom', None)
  if geom is None:
    geom = _probe_rmuc_geometry(env)
    env._rmuc_geom = geom
  return geom


@dataclass(kw_only=True)
class RMUCDriveCommandCfg(CommandTermCfg):
  entity_name: str = 'robot'
  resampling_time_range: tuple[float, float] = (1.6, 3.2)
  v_min_rev: float = -3.0
  v_max_fwd: float = float(WC.SPEED)
  wz_max: float = 4.5
  eval_mode: bool = False

  def build(self, env):
    return RMUCDriveCommand(self, env)


class RMUCDriveCommand(CommandTerm):
  """Unified command & corridor/free-roam state manager on the real RMUC2027 field."""

  cfg: RMUCDriveCommandCfg

  def __init__(self, cfg: RMUCDriveCommandCfg, env):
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

    # Per-env task assignment (populated on reset_rmuc_pose)
    self.is_roam = torch.zeros(n, dtype=torch.bool, device=dev)
    self.corridor_id = torch.zeros(n, dtype=torch.long, device=dev)
    self.origin_xy = torch.zeros(n, 2, device=dev)
    self.spawn_xy = torch.zeros(n, 2, device=dev)
    self.spawn_ds = torch.zeros(n, device=dev)
    self.u_dir = torch.zeros(n, 2, device=dev)
    self.u_dir[:, 0] = 1.0
    self.v_dir = torch.zeros(n, 2, device=dev)
    self.v_dir[:, 1] = 1.0
    self.path_v_dir = torch.zeros(n, 2, device=dev)
    self.path_v_dir[:, 1] = 1.0
    self.route_yaw = torch.zeros(n, device=dev)
    self.route_gate = torch.full((n,), 2.0, device=dev)
    self.route_fin = torch.full((n,), 4.0, device=dev)
    self.route_hold = torch.full((n,), 0.35, device=dev)

    # Randomized initial command pre-phase (standstill / crawl / reverse-then-attack / immediate)
    self.start_hold = torch.zeros(n, device=dev)
    self.init_phase_v = torch.zeros(n, device=dev)
    self.init_cruise = torch.full((n,), 3.2, device=dev)
    self.corridor_won = torch.zeros(n, dtype=torch.bool, device=dev)
    self.gate_stable_s = torch.zeros(n, device=dev)
    self.gate_won = torch.zeros(n, dtype=torch.bool, device=dev)
    self.won_s = torch.zeros(n, device=dev)
    self.max_ds = torch.zeros(n, device=dev)
    self.cur_ds = torch.zeros(n, device=dev)
    self.cur_lat = torch.zeros(n, device=dev)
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

  def reset(self, env_ids):
    if env_ids is not None and len(env_ids):
      self.corridor_won[env_ids] = False
      self.gate_stable_s[env_ids] = 0.0
      self.gate_won[env_ids] = False
      self.won_s[env_ids] = 0.0
      self.max_ds[env_ids] = self.spawn_ds[env_ids]
      self.cur_ds[env_ids] = self.spawn_ds[env_ids]
      self.cur_lat[env_ids] = 0.0
      self.stall_s[env_ids] = 0.0
      self.yaw_rate[env_ids] = 0.0
      self.vx_err_sum[env_ids] = 0.0
      self.gy_abs_sum[env_ids] = 0.0
      self.ep_steps[env_ids] = 0.0
    out = super().reset(env_ids)
    if env_ids is not None and len(env_ids):
      roam = self.is_roam[env_ids]
      corr = ~roam
      if bool(corr.any()):
        c_ids = env_ids[corr]
        # Apply physically consistent initial command profile prepared in reset_rmuc_pose
        self.cruise[c_ids] = self.init_cruise[c_ids]
        self.heading_target[c_ids] = self.route_yaw[c_ids]
        self.follow_heading[c_ids] = True
        self.spin_flag[c_ids] = False
        self.stand_flag[c_ids] = False
      if bool(roam.any()):
        self.start_hold[env_ids[roam]] = 0.0
        self.init_phase_v[env_ids[roam]] = 0.0
    return out

  def _resample_command(self, env_ids):
    if len(env_ids) == 0:
      return
    dev = self.device
    roam = self.is_roam[env_ids]
    corr = ~roam
    if bool(corr.any()):
      c_ids = env_ids[corr]
      # Keep corridor target heading & brisk cruise speed (only light speed variation mid-episode)
      self.follow_heading[c_ids] = True
      self.spin_flag[c_ids] = False
      self.stand_flag[c_ids] = False
      self.heading_target[c_ids] = self.route_yaw[c_ids]
      self.cruise[c_ids] = torch.where(
        self.cruise[c_ids] < 1.0,
        2.6 + 1.0 * torch.rand(len(c_ids), device=dev),
        (self.cruise[c_ids] + (torch.rand(len(c_ids), device=dev) * 0.5 - 0.25)).clamp(2.2, self.cfg.v_max_fwd),
      )

    if bool(roam.any()):
      r_ids = env_ids[roam]
      m = len(r_ids)
      u = torch.rand(m, device=dev)
      stand = u < 0.10
      spin = (u >= 0.10) & (u < 0.20)
      rev = (u >= 0.20) & (u < 0.35)
      fwd = ~(stand | spin | rev)

      pos_xy = self.robot.data.root_link_pos_w[r_ids, :2]
      head = self.robot.data.heading_w[r_ids]
      # Pick a heading change, biasing smoothly back toward the arena interior when near boundaries
      delta = (torch.rand(m, device=dev) * 2.0 - 1.0) * 1.4
      tgt = head + delta
      near_edge = (pos_xy[:, 0].abs() > 10.0) | (pos_xy[:, 1].abs() > 5.5)
      inward = torch.atan2(-pos_xy[:, 1], -pos_xy[:, 0]) + (torch.rand(m, device=dev) - 0.5) * 0.9
      tgt = torch.where(near_edge, inward, tgt)
      tgt = torch.atan2(tgt.sin(), tgt.cos())

      v_fwd = 1.6 + 2.0 * torch.rand(m, device=dev)
      v_rev = -(0.6 + 2.4 * torch.rand(m, device=dev))
      v_spin = torch.where(torch.rand(m, device=dev) < 0.5, torch.zeros(m, device=dev), 0.8 * torch.rand(m, device=dev))
      wz_spin = (2.8 + 1.7 * torch.rand(m, device=dev)) * torch.where(torch.rand(m, device=dev) < 0.5, 1.0, -1.0)

      self.stand_flag[r_ids] = stand
      self.spin_flag[r_ids] = spin
      self.follow_heading[r_ids] = fwd | rev
      self.heading_target[r_ids] = tgt
      self.cruise[r_ids] = torch.where(stand, 0.0, torch.where(spin, v_spin, torch.where(rev, v_rev, v_fwd)))
      self.yaw_rate[r_ids] = torch.where(spin, wz_spin, 0.0)

  def _update_command(self, env_ids: torch.Tensor | None = None):
    r = self.robot.data
    dt = self._env.step_dt if env_ids is None else 0.0
    pos_xy = r.root_link_pos_w[:, :2]
    head = r.heading_w
    corr = ~self.is_roam

    # Corridor station (along obstacle normal u_dir from base origin) & lateral deviation (from commanded oblique line)
    rel = pos_xy - self.origin_xy
    ds = (rel * self.u_dir).sum(dim=1)
    lat = ((pos_xy - self.spawn_xy) * self.path_v_dir).sum(dim=1)
    self.cur_ds = ds
    self.cur_lat = lat
    prev_max = self.max_ds.clone()
    self.max_ds = torch.where(corr, torch.maximum(self.max_ds, ds), self.max_ds)

    holding = self.start_hold > 0.0
    self.start_hold = (self.start_hold - dt).clamp(min=0.0)

    # Corridor finish-zone brake (well past gate + hold margin, safely before far perimeter walls)
    finished = corr & (ds >= self.route_fin)
    self.corridor_won |= finished
    self.won_s = torch.where(self.corridor_won, self.won_s + dt, torch.zeros_like(self.won_s))

    # Stall detection on active corridors
    gained = (self.max_ds - prev_max) > 0.008
    moving = corr & (~self.corridor_won) & (~holding) & (self.cruise > 0.4)
    self.stall_s = torch.where(moving & (~gained), self.stall_s + dt, torch.zeros_like(self.stall_s))

    # Free-roam dynamic boundary & central-pillar avoidance steering
    roam_edge = self.is_roam & ((pos_xy[:, 0].abs() > 11.4) | (pos_xy[:, 1].abs() > 6.2))
    roam_pillar = self.is_roam & (pos_xy[:, 0].abs() < 1.65) & (pos_xy[:, 1].abs() < 1.65)
    if bool(roam_edge.any()):
      inward = torch.atan2(-pos_xy[:, 1], -pos_xy[:, 0])
      self.heading_target = torch.where(roam_edge, inward, self.heading_target)
      self.follow_heading |= roam_edge
      self.spin_flag &= ~roam_edge
      self.cruise = torch.where(roam_edge & (self.cruise < 0.0), -self.cruise, self.cruise)
    if bool(roam_pillar.any()):
      away = torch.atan2(pos_xy[:, 1], pos_xy[:, 0])
      self.heading_target = torch.where(roam_pillar, away, self.heading_target)
      self.follow_heading |= roam_pillar
      self.spin_flag &= ~roam_pillar
      self.cruise = torch.where(roam_pillar & (self.cruise < 0.0), -self.cruise, self.cruise)

    # Match ModeCommand (Arena & real teleop) heading-follow semantics exactly
    raw_err = self.heading_target - head
    err = torch.atan2(raw_err.sin(), raw_err.cos())
    wz_follow = (2.4 * err).clamp(-2.5, 2.5)

    # During randomized initial command phase: apply init_phase_v (0.0 standstill, slow crawl, or brief reverse)
    # and keep heading aligned except during dead-still hold (so misaligned starts steer cleanly into the obstacle!)
    still_hold = holding & (self.init_phase_v.abs() < 0.05)
    v_active = torch.where(holding, self.init_phase_v, self.cruise)
    v_cmd = torch.where(self.stand_flag | self.corridor_won, torch.zeros_like(v_active), v_active)
    wz_cmd = torch.where(
      self.stand_flag | self.corridor_won | still_hold,
      torch.zeros_like(wz_follow),
      torch.where(self.spin_flag, self.yaw_rate, torch.where(self.follow_heading, wz_follow, self.yaw_rate)),
    )
    self.vel_command_b[:, 0] = v_cmd
    self.vel_command_b[:, 1] = 0.0
    self.vel_command_b[:, 2] = wz_cmd

  def _update_metrics(self):
    r = self.robot.data
    vx_err = (r.root_link_lin_vel_b[:, 0] - self.vel_command_b[:, 0]).abs()
    gy_abs = r.projected_gravity_b[:, 1].abs()
    self.vx_err_sum += vx_err
    self.gy_abs_sum += gy_abs
    self.ep_steps += 1.0
    denom = self.ep_steps.clamp_min(1.0)
    self.metrics['vx_err'] = self.vx_err_sum / denom
    self.metrics['gy_abs'] = self.gy_abs_sum / denom
    self.metrics['corridor_progress'] = (self.max_ds / self.route_fin.clamp_min(1.0)).clamp(0.0, 1.0)


def reset_rmuc_pose(env, env_ids):
  """Spawn envs across 36 mirrored RMUC obstacle corridors and whole-field free-roam pool.

  Randomizes all four key real-driving variables on obstacle approaches:
    1. Starting distance to obstacle across ray-verified safe [ds_min, ds_max]
    2. Approach heading angle (oblique crossing up to +-28 deg + chassis yaw misalignment up to +-38 deg)
    3. Initial command profile (standstill-to-attack, immediate cruise, crawl-to-burst, reverse-to-attack, moderate speed)
    4. Initial body state (roll/pitch tilt, linear/angular velocity, crouched/extended leg pose & wheel speed)
  """
  if len(env_ids) == 0:
    return
  geom = _ensure_rmuc_geom(env)
  tw: RMUCDriveCommand = env.command_manager.get_term('twist')
  dev = env.device
  m = len(env_ids)

  is_roam = torch.rand(m, device=dev) < ROAM_FRAC
  tw.is_roam[env_ids] = is_roam

  pose = torch.zeros(m, 7, device=dev)
  vel_w = torch.zeros(m, 6, device=dev)
  yaw_arr = torch.zeros(m, device=dev)
  roll_arr = torch.zeros(m, device=dev)
  pitch_arr = torch.zeros(m, device=dev)
  vx_body_arr = torch.zeros(m, device=dev)

  corr_mask = ~is_roam
  if bool(corr_mask.any()):
    mc = int(corr_mask.sum().item())
    c_idx = torch.multinomial(geom['c_probs'], mc, replacement=True)
    base_xy = geom['c_xy'][c_idx]
    base_yaw = geom['c_yaw'][c_idx]
    u0 = torch.stack((base_yaw.cos(), base_yaw.sin()), dim=1)
    v0 = torch.stack((-u0[:, 1], u0[:, 0]), dim=1)

    # 1. Randomized starting distance to obstacle across ray-verified safe [ds_min, ds_max]
    ds_lo = geom['c_ds_min'][c_idx]
    ds_hi = geom['c_ds_max'][c_idx]
    # 20% near-nominal Arena distribution, 80% broad distance spectrum (close foot-of-wall to long run-up)
    broad_d = torch.rand(mc, device=dev) < 0.80
    j_ds_broad = ds_lo + torch.rand(mc, device=dev) * (ds_hi - ds_lo).clamp_min(0.05)
    j_ds_nom = ((torch.rand(mc, device=dev) * 2.0 - 1.0) * 0.25).clamp(ds_lo, ds_hi)
    j_ds = torch.where(broad_d, j_ds_broad, j_ds_nom)

    max_lat = geom['c_max_lat'][c_idx]
    j_lat = (torch.rand(mc, device=dev) * 2.0 - 1.0) * max_lat
    xy_center = base_xy + u0 * j_ds.unsqueeze(-1)
    xy = xy_center + v0 * j_lat.unsqueeze(-1)
    xy[:, 0] = xy[:, 0].clamp(-12.8, 12.8)
    xy[:, 1] = xy[:, 1].clamp(-7.2, 7.2)

    # Exact compiled CAD surface height at the shifted (x, y); fall back to centerline if j_lat hit a side curb
    z_center = _lookup_grid_z(geom, xy_center)
    z_surf = _lookup_grid_z(geom, xy)
    bad_lat = (z_surf - z_center).abs() > 0.08
    xy = torch.where(bad_lat.unsqueeze(-1), xy_center, xy)
    z_surf = torch.where(bad_lat, z_center, z_surf)
    j_z = torch.rand(mc, device=dev) * 0.035

    # 2. Randomized approach heading angle:
    #    - oblique_yaw rotates the target travel axis across the obstacle (up to +-28 deg)
    #    - misalign_yaw rotates initial chassis heading off target axis (turn-into-obstacle starts)
    max_obl = geom['c_max_obl'][c_idx]
    oblique_mask = torch.rand(mc, device=dev) < 0.70
    oblique_yaw = torch.where(oblique_mask, (torch.rand(mc, device=dev) * 2.0 - 1.0) * max_obl, torch.zeros(mc, device=dev))
    tgt_yaw = base_yaw + oblique_yaw
    tgt_yaw = torch.atan2(tgt_yaw.sin(), tgt_yaw.cos())

    narrow = max_obl < math.radians(15.0)
    mis_max = torch.where(narrow, torch.full((mc,), 0.36, device=dev), torch.full((mc,), 0.66, device=dev))
    big_mis = torch.rand(mc, device=dev) < 0.50
    misalign_yaw = torch.where(
      big_mis,
      (torch.rand(mc, device=dev) * 2.0 - 1.0) * mis_max,
      (torch.rand(mc, device=dev) * 2.0 - 1.0) * 0.16,
    )
    h = tgt_yaw + misalign_yaw
    h = torch.atan2(h.sin(), h.cos())

    # 3. Randomized initial command profile (5 realistic operator profiles)
    u_cmd = torch.rand(mc, device=dev)
    p_stand = u_cmd < 0.35                           # standstill hold -> full/brisk attack
    p_immed = (u_cmd >= 0.35) & (u_cmd < 0.60)       # immediate flying attack
    p_crawl = (u_cmd >= 0.60) & (u_cmd < 0.75)       # slow crawl -> burst
    p_rev = (u_cmd >= 0.75) & (u_cmd < 0.90)         # reverse (S) -> sudden forward (W)
    # remaining 10%: moderate-speed crossing (1.4..2.4 m/s)

    phase_s = torch.where(
      p_stand, 0.35 + 0.70 * torch.rand(mc, device=dev),
      torch.where(
        p_crawl | p_rev, 0.25 + 0.35 * torch.rand(mc, device=dev),
        torch.where(p_immed, torch.zeros(mc, device=dev), 0.30 * torch.rand(mc, device=dev)),
      ),
    )
    phase_v = torch.where(
      p_crawl, 0.45 + 0.65 * torch.rand(mc, device=dev),
      torch.where(p_rev, -(0.80 + 1.60 * torch.rand(mc, device=dev)), torch.zeros(mc, device=dev)),
    )
    u_spd = torch.rand(mc, device=dev)
    fast_cruise = torch.where(u_spd < 0.55, 3.0 + 0.6 * torch.rand(mc, device=dev), 2.1 + 1.1 * torch.rand(mc, device=dev))
    mod_cruise = 1.4 + 1.0 * torch.rand(mc, device=dev)
    cruise = torch.where(u_cmd >= 0.90, mod_cruise, fast_cruise)

    # 4. Randomized initial body state (70% dynamic/perturbed states, 30% crisp settled states)
    dyn = torch.rand(mc, device=dev) < 0.70
    # Scale initial pitch/roll gently during standstill hold so settled starts remain crisp
    tilt_scale = torch.where(p_stand, torch.full((mc,), 0.45, device=dev), torch.ones(mc, device=dev))
    r_c = torch.where(dyn, (torch.rand(mc, device=dev) * 2.0 - 1.0) * math.radians(10.0) * tilt_scale, torch.zeros(mc, device=dev))
    p_c = torch.where(dyn, (torch.rand(mc, device=dev) * 2.0 - 1.0) * math.radians(12.0) * tilt_scale, torch.zeros(mc, device=dev))

    # Initial body velocity consistent with command profile & obstacle clearance (never launch into wall on step 0)
    has_runway = (ds_hi - j_ds) > 0.35
    vx_fly = torch.where(has_runway, (torch.rand(mc, device=dev) * 3.2 - 0.6), (torch.rand(mc, device=dev) * 1.4 - 0.5))
    vx_stand = (torch.rand(mc, device=dev) * 2.0 - 1.0) * 0.25
    vx_rev = -(0.3 + 1.1 * torch.rand(mc, device=dev))
    vx_c = torch.where(
      ~dyn, torch.zeros(mc, device=dev),
      torch.where(p_stand, vx_stand, torch.where(p_rev, vx_rev, vx_fly)),
    )
    vy_c = torch.where(dyn, (torch.rand(mc, device=dev) * 2.0 - 1.0) * 0.35 * tilt_scale, torch.zeros(mc, device=dev))
    vz_c = torch.where(dyn, (torch.rand(mc, device=dev) * 2.0 - 1.0) * 0.20 * tilt_scale, torch.zeros(mc, device=dev))
    wx_c = torch.where(dyn, (torch.rand(mc, device=dev) * 2.0 - 1.0) * 0.70 * tilt_scale, torch.zeros(mc, device=dev))
    wy_c = torch.where(dyn, (torch.rand(mc, device=dev) * 2.0 - 1.0) * 0.70 * tilt_scale, torch.zeros(mc, device=dev))
    wz_c = torch.where(dyn, (torch.rand(mc, device=dev) * 2.0 - 1.0) * 1.60 * tilt_scale, torch.zeros(mc, device=dev))

    ch, sh = h.cos(), h.sin()
    pose[corr_mask, :2] = xy
    pose[corr_mask, 2] = (z_surf + 0.30 + j_z).clamp(min=0.18)
    yaw_arr[corr_mask] = h
    roll_arr[corr_mask] = r_c
    pitch_arr[corr_mask] = p_c
    vx_body_arr[corr_mask] = vx_c
    vel_w[corr_mask, 0] = vx_c * ch - vy_c * sh
    vel_w[corr_mask, 1] = vx_c * sh + vy_c * ch
    vel_w[corr_mask, 2] = vz_c
    vel_w[corr_mask, 3] = wx_c * ch - wy_c * sh
    vel_w[corr_mask, 4] = wx_c * sh + wy_c * ch
    vel_w[corr_mask, 5] = wz_c

    c_env_ids = env_ids[corr_mask]
    tw.corridor_id[c_env_ids] = c_idx
    tw.origin_xy[c_env_ids] = base_xy
    tw.spawn_xy[c_env_ids] = xy
    tw.spawn_ds[c_env_ids] = ((xy - base_xy) * u0).sum(dim=1)
    tw.u_dir[c_env_ids] = u0
    tw.v_dir[c_env_ids] = v0
    tw.path_v_dir[c_env_ids] = torch.stack((-tgt_yaw.sin(), tgt_yaw.cos()), dim=1)
    tw.route_yaw[c_env_ids] = tgt_yaw
    tw.route_gate[c_env_ids] = geom['c_gate'][c_idx]
    tw.route_fin[c_env_ids] = geom['c_fin'][c_idx]
    tw.route_hold[c_env_ids] = geom['c_hold'][c_idx]
    tw.start_hold[c_env_ids] = phase_s
    tw.init_phase_v[c_env_ids] = phase_v
    tw.init_cruise[c_env_ids] = cruise

  if bool(is_roam.any()):
    mr = int(is_roam.sum().item())
    pool = geom['free_spawns']
    p_idx = torch.randint(0, len(pool), (mr,), device=dev)
    sp = pool[p_idx]
    h = (torch.rand(mr, device=dev) * 2.0 - 1.0) * math.pi
    xy_r = sp[:, :2] + (torch.rand(mr, 2, device=dev) * 2.0 - 1.0) * 0.20
    xy_r[:, 0] = xy_r[:, 0].clamp(-12.6, 12.6)
    xy_r[:, 1] = xy_r[:, 1].clamp(-7.0, 7.0)
    z_r = _lookup_grid_z(geom, xy_r)

    dyn_r = torch.rand(mr, device=dev) < 0.65
    r_r = torch.where(dyn_r, (torch.rand(mr, device=dev) * 2.0 - 1.0) * math.radians(10.0), torch.zeros(mr, device=dev))
    p_r = torch.where(dyn_r, (torch.rand(mr, device=dev) * 2.0 - 1.0) * math.radians(12.0), torch.zeros(mr, device=dev))
    vx_r = torch.where(dyn_r, (torch.rand(mr, device=dev) * 4.4 - 2.0), torch.zeros(mr, device=dev))
    vy_r = torch.where(dyn_r, (torch.rand(mr, device=dev) * 2.0 - 1.0) * 0.35, torch.zeros(mr, device=dev))
    wz_r = torch.where(dyn_r, (torch.rand(mr, device=dev) * 2.0 - 1.0) * 2.5, torch.zeros(mr, device=dev))

    ch, sh = h.cos(), h.sin()
    pose[is_roam, :2] = xy_r
    pose[is_roam, 2] = (z_r + 0.30 + torch.rand(mr, device=dev) * 0.035).clamp(min=0.18)
    yaw_arr[is_roam] = h
    roll_arr[is_roam] = r_r
    pitch_arr[is_roam] = p_r
    vx_body_arr[is_roam] = vx_r
    vel_w[is_roam, 0] = vx_r * ch - vy_r * sh
    vel_w[is_roam, 1] = vx_r * sh + vy_r * ch
    vel_w[is_roam, 5] = wz_r

    r_env_ids = env_ids[is_roam]
    tw.corridor_id[r_env_ids] = -1
    tw.origin_xy[r_env_ids] = xy_r
    tw.spawn_xy[r_env_ids] = xy_r
    tw.spawn_ds[r_env_ids] = 0.0
    tw.u_dir[r_env_ids] = torch.stack((ch, sh), dim=1)
    tw.v_dir[r_env_ids] = torch.stack((-sh, ch), dim=1)
    tw.path_v_dir[r_env_ids] = torch.stack((-sh, ch), dim=1)
    tw.route_yaw[r_env_ids] = h
    tw.route_gate[r_env_ids] = 1e6
    tw.route_fin[r_env_ids] = 1e6
    tw.route_hold[r_env_ids] = 0.50

  pose[:, 3:7] = _euler_zyx_to_quat(roll_arr, pitch_arr, yaw_arr)

  robot = env.scene['robot']
  robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(vel_w, env_ids=env_ids)

  # Randomized initial leg stance/crouch & velocity + wheel speed matched to initial body vx
  hips, wheels, _ = R.refs(env)
  jpos = robot.data.default_joint_pos[env_ids].clone()
  jvel = torch.zeros_like(jpos)
  dyn_j = (torch.rand(m, 1, device=dev) < 0.70).float()
  jpos[:, hips] = jpos[:, hips] + dyn_j * (torch.rand(m, len(hips), device=dev) * 2.0 - 1.0) * 0.18
  jvel[:, hips] = dyn_j * (torch.rand(m, len(hips), device=dev) * 2.0 - 1.0) * 1.2
  # Wheel angular speed aligned to initial forward velocity (Left +, Right - in robot convention)
  w_rad = (vx_body_arr / 0.06).clamp(-45.0, 45.0)
  jvel[:, wheels[0]] = w_rad + dyn_j[:, 0] * (torch.rand(m, device=dev) * 6.0 - 3.0)
  jvel[:, wheels[1]] = -w_rad + dyn_j[:, 0] * (torch.rand(m, device=dev) * 6.0 - 3.0)
  robot.write_joint_state_to_sim(jpos, jvel, env_ids=env_ids)
  if hasattr(env, '_ovt_steps'):
    env._ovt_steps[env_ids] = 0.0


def rmuc_corridor_done(env) -> torch.Tensor:
  tw: RMUCDriveCommand = env.command_manager.get_term('twist')
  return (~tw.is_roam) & (tw.won_s >= 0.8)


def rmuc_stalled_out(env) -> torch.Tensor:
  tw: RMUCDriveCommand = env.command_manager.get_term('twist')
  return (~tw.is_roam) & (tw.stall_s >= 3.5)


def rmuc_offtrack(env) -> torch.Tensor:
  tw: RMUCDriveCommand = env.command_manager.get_term('twist')
  return (~tw.is_roam) & ((tw.cur_lat.abs() > 1.35) | (tw.cur_ds < (tw.spawn_ds - 1.65)))


class RMUCTracker:
  """4-head decomposed AME-2 reward tracker on the real RMUC2027 field.

  Matches ``wheelleg.ame2_course.CourseTracker`` head-for-head (vel, task,
  balance, smooth) so one shared ``AME2MoECritic`` values both procedural
  and real-RMUC rollouts with consistent return scales.
  """

  def __init__(self, env):
    self.e = env
    n, dev = env.num_envs, env.device
    self.prev_action = torch.zeros(n, 6, device=dev)
    self.prev2_action = torch.zeros(n, 6, device=dev)
    self.prev_ds = torch.zeros(n, device=dev)
    self.prev_vz = torch.zeros(n, device=dev)
    self.air_time = torch.zeros(n, device=dev)
    self.wheel_age = torch.ones(n, 2, device=dev)
    self.gate_paid = torch.zeros(n, dtype=torch.bool, device=dev)
    self.won_paid = torch.zeros(n, dtype=torch.bool, device=dev)
    self.last_gate_won = torch.zeros(n, dtype=torch.bool, device=dev)
    self.last_is_roam = torch.zeros(n, dtype=torch.bool, device=dev)
    self.reset(torch.arange(n, device=dev))

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = torch.arange(self.e.num_envs, device=self.e.device)
    if len(env_ids) == 0:
      return
    tw: RMUCDriveCommand = self.e.command_manager.get_term('twist')
    self.prev_action[env_ids] = 0.0
    self.prev2_action[env_ids] = 0.0
    self.prev_ds[env_ids] = tw.cur_ds[env_ids]
    self.prev_vz[env_ids] = 0.0
    self.air_time[env_ids] = 0.0
    self.wheel_age[env_ids] = 1.0
    self.gate_paid[env_ids] = False
    self.won_paid[env_ids] = False
    self.last_gate_won[env_ids] = False
    self.last_is_roam[env_ids] = tw.is_roam[env_ids]

  def step_rewards(
    self,
    ground_z: torch.Tensor,
    roughness: torch.Tensor,
    overturn: torch.Tensor,
    nan_term: torch.Tensor,
    done: torch.Tensor | None = None,
    gt_map: torch.Tensor | None = None,
  ) -> torch.Tensor:
    e = self.e
    r = e.scene['robot'].data
    dt = e.step_dt
    tw: RMUCDriveCommand = e.command_manager.get_term('twist')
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
    self.wheel_age = torch.where(wc, torch.zeros_like(self.wheel_age), self.wheel_age + dt)
    body_hits = (e.scene['body_contact'].data.found.reshape(e.num_envs, -1) > 0).float().sum(dim=1)

    flat_ground = (roughness < 0.060).float()
    is_roam = tw.is_roam
    is_corr = ~is_roam

    # Pure-geometry terrain classifiers directly from exact 2-layer GT elevation map
    if gt_map is not None:
      lat_slope = (gt_map[:, 0, 6, 4:9].mean(dim=1) - gt_map[:, 0, 2, 4:9].mean(dim=1)).abs() / 0.4
      level_ground = ((roughness < 0.060) & (lat_slope < 0.06)).float()
      ahead_hi = gt_map[:, 0, 2:7, 6:16]
      ahead_lo = gt_map[:, 1, 2:7, 6:16]
      step_dz = (ahead_hi[:, :, 1:] - ahead_hi[:, :, :-1]).amax(dim=(1, 2)).clamp(min=0.0)
      overhang_ahead = (ahead_hi - ahead_lo).amax(dim=(1, 2)).clamp(min=0.0)
      h_ahead = ahead_hi.amax(dim=(1, 2)).clamp(min=0.0)
      near_jump = (((step_dz > 0.14) & (step_dz < 0.46)) | (overhang_ahead > 0.05)) & (~tw.corridor_won) & (v_cmd > 0.3)
    else:
      lat_slope = torch.zeros_like(roughness)
      level_ground = flat_ground
      h_ahead = torch.zeros_like(roughness)
      near_jump = torch.zeros_like(is_roam)

    w_pos = r.geom_pos_w[:, wheel_geoms]

    # ---- Head 0: Velocity & Yaw Tracking ----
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

    # ---- Head 1: RMUC Traversal Progress, Pure-Geometry Clearance & Clean Deck Stability ----
    ds_rate = ((tw.cur_ds - self.prev_ds) / dt).clamp(-0.8, 4.2)
    if done is not None:
      ds_rate = ds_rate.masked_fill(done.bool(), 0.0)
    self.prev_ds = tw.cur_ds.detach().clone()

    holding = tw.start_hold > 0.0
    r_prog = is_corr.float() * (~tw.corridor_won).float() * (~holding).float() * 1.15 * ds_rate
    r_lat = -0.55 * is_corr.float() * (tw.cur_lat.abs() - 0.30).clamp(min=0.0).square()

    # Pure-geometry wheel-clearance shaping before vertical lips/steps/beams (identical to ame2_course)
    w_min_z = w_pos[:, :, 2].amin(dim=1)
    wheel_clr = (w_min_z - ground_z - 0.06).clamp(0.0, 0.50)
    target_clr = (h_ahead + 0.02).clamp(0.14, 0.46)
    r_jump_clr = near_jump.float() * 3.8 * (wheel_clr / target_clr).clamp(0.0, 1.0)
    r_jump_up = near_jump.float() * 0.90 * vz.clamp(0.0, 2.2)

    # Post-gate clean planted landing & crest-absorption shaping (prevents highland/ramp_up bounce-overshoot!)
    past_gate = is_corr & (tw.cur_ds > tw.route_gate) & (tw.cur_lat.abs() < 0.72)
    clean_planted = past_gate & (self.wheel_age <= 0.060001).all(dim=1) & (up > 0.94) & (body_hits == 0.0) & (vz.abs() < 0.30)
    tw.gate_stable_s = torch.where(clean_planted, tw.gate_stable_s + dt, torch.zeros_like(tw.gate_stable_s))
    tw.gate_won |= clean_planted & (tw.gate_stable_s >= tw.route_hold - 1e-6)

    newly_gate = tw.gate_won & (~self.gate_paid)
    self.gate_paid |= newly_gate
    r_deck_plant = past_gate.float() * (1.8 * clean_planted.float() - 1.2 * (vz.abs() - 0.25).clamp(min=0.0))
    r_gate_win = 28.0 * newly_gate.float() / dt

    newly_fin = tw.corridor_won & (~self.won_paid)
    self.won_paid |= newly_fin
    r_fin = 16.0 * newly_fin.float() / dt

    stalled_t = e.termination_manager.get_term('stalled_out') if 'stalled_out' in e.termination_manager.active_terms else torch.zeros_like(overturn)
    offtrack_t = e.termination_manager.get_term('corridor_offtrack') if 'corridor_offtrack' in e.termination_manager.active_terms else torch.zeros_like(overturn)
    bad_term = (overturn | nan_term | stalled_t | offtrack_t).float()
    head_task = r_prog + r_lat + r_jump_clr + r_jump_up + r_deck_plant + r_gate_win + r_fin

    # Update EMA success on done envs using pre-reset snapshots (step() auto-resets tw before step_rewards!)
    if done is not None and bool(done.any()):
      d_ids = done.bool().nonzero().flatten()
      was_roam = self.last_is_roam[d_ids]
      was_gate_won = self.last_gate_won[d_ids]
      ok = torch.where(was_roam, bad_term[d_ids] == 0.0, was_gate_won & (bad_term[d_ids] == 0.0))
      tw.ema_success[d_ids] = 0.85 * tw.ema_success[d_ids] + 0.15 * ok.float()
    alive_b = ~done.bool() if done is not None else torch.ones_like(is_roam)
    self.last_gate_won = torch.where(alive_b, tw.gate_won, self.last_gate_won)
    self.last_is_roam = torch.where(alive_b, tw.is_roam, self.last_is_roam)

    # ---- Head 2: Balance, Active Roll Leveling & Planted Deck Stability ----
    roll_scale = torch.where(wheel_air, torch.full_like(up, 0.55), torch.ones_like(up))
    r_roll = roll_scale * (1.45 * torch.exp(-(gy / 0.025).square()) - 48.0 * gy.square())
    pitch_scale = torch.where(near_jump | wheel_air, torch.full_like(up, 0.25), torch.ones_like(up))
    r_pitch = -pitch_scale * (8.5 * gx.square())
    r_ang_xy = -torch.where(near_jump | wheel_air, torch.full_like(up, 0.03), torch.full_like(up, 0.12)) * (wx.square() + wy.square()).clamp(max=25.0)
    base_h = (r.root_link_pos_w[:, 2] - ground_z).clamp(-0.2, 1.2)
    h_tgt = torch.where(lat_slope > 0.06, torch.full_like(base_h, 0.24), torch.full_like(base_h, 0.28))
    height_gate = flat_ground * (~near_jump).float()
    r_height = height_gate * (0.85 * torch.exp(-((base_h - h_tgt) / 0.035).square()) - 14.0 * (base_h - h_tgt).square().clamp(max=0.10))
    r_unreq_air = -1.8 * height_gate * (self.air_time > 0.12).float()
    r_vz_damp = -2.2 * (height_gate + 0.5 * past_gate.float()).clamp(max=1.5) * vz.square().clamp(max=4.0)
    r_plant = -1.4 * height_gate * (~wc.all(dim=1)).float()

    w_delta_w = w_pos[:, 0] - w_pos[:, 1]
    w_delta_b = quat_apply_inverse(r.root_link_quat_w, w_delta_w)
    r_sym = -1.0 * level_ground * (~near_jump).float() * (~wheel_air).float() * (
      ((w_delta_b[:, 0].abs() - 0.025).clamp(min=0.0) / 0.08)
      + ((w_delta_b[:, 2].abs() - 0.012).clamp(min=0.0) / 0.045)
    )
    r_body = -2.8 * body_hits
    head_balance = r_roll + r_pitch + r_ang_xy + r_height + r_unreq_air + r_vz_damp + r_plant + r_sym + r_body

    # ---- Head 3: Smoothness, Soft Landings & Actuator Efficiency ----
    act = e.action_manager.action.clamp(-1.5, 1.5)
    d1 = (act - self.prev_action).square().sum(dim=-1)
    d2 = (act - 2.0 * self.prev_action + self.prev2_action).square().sum(dim=-1)
    tau_leg = r.actuator_force[:, :4].square().sum(dim=-1)
    qd_leg = r.joint_vel[:, hips].square().sum(dim=-1)
    az = ((vz - self.prev_vz) / dt).abs()
    self.prev_vz = vz.detach().clone()
    smooth_scale = torch.where(near_jump | wheel_air, torch.full_like(up, 0.20), torch.ones_like(up))
    r_impact = -0.018 * (~wheel_air).float() * (az - 14.0).clamp(min=0.0)
    head_smooth = smooth_scale * (-0.020 * d1 - 0.008 * d2 - 1.5e-5 * tau_leg - 2.0e-4 * qd_leg) + r_impact

    self.prev2_action = self.prev_action.clone()
    self.prev_action = act.detach().clone()

    if done is not None:
      alive_mask = (~done.bool()).float()
      head_vel = head_vel * alive_mask
      head_task = head_task * alive_mask - 200.0 * bad_term
      head_balance = head_balance * alive_mask - 120.0 * (overturn | nan_term).float()
      head_smooth = head_smooth * alive_mask
    else:
      head_task = head_task - 200.0 * bad_term
      head_balance = head_balance - 120.0 * (overturn | nan_term).float()

    return torch.stack((head_vel, head_task, head_balance, head_smooth), dim=-1) * dt


def config(
  mode: str,
  num_envs: int,
  seed: int,
  *,
  eval_mode: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Build the real RMUC2027 field environment config for Stage 1 Teacher or Stage 2 Student."""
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

  gen = TerrainGeneratorCfg(
    size=(28.0, 16.0), border_width=0.0, num_rows=1, num_cols=1, curriculum=False,
    sub_terrains={'rmuc2027': F.FieldTerrainCfg(spawn=(-10.0, -2.0), perimeter_walls=True)}, add_lights=False,
  )

  dummy_obs = ObservationGroupCfg(
    terms={'base_ang_vel': ObservationTermCfg(func=T.envs_mdp.base_ang_vel)},
    concatenate_terms=True, enable_corruption=False,
  )
  observations = {'actor': dummy_obs}
  commands = {'twist': RMUCDriveCommandCfg(eval_mode=eval_mode)}
  if mode == 'student':
    commands['skill'] = AC.PerceptionOnlySkillCfg()
    observations.update(ST.student_groups())

  events = {
    'reset_base': EventTermCfg(func=reset_rmuc_pose, mode='reset', params={}),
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
      params={'velocity_range': {'x': (-0.35, 0.35), 'y': (-0.25, 0.25), 'yaw': (-0.4, 0.4)}},
    )

  terminations = {
    'time_out': TerminationTermCfg(func=T.envs_mdp.time_out, time_out=True),
    'overturn': TerminationTermCfg(func=T.sustained_overturn, params={'up_threshold': 0.25, 'sustain_s': 0.35}),
    'nan': TerminationTermCfg(func=T.envs_mdp.nan_detection),
  }
  if not eval_mode:
    terminations['corridor_done'] = TerminationTermCfg(func=rmuc_corridor_done, time_out=True)
    terminations['stalled_out'] = TerminationTermCfg(func=rmuc_stalled_out, time_out=False)
    terminations['corridor_offtrack'] = TerminationTermCfg(func=rmuc_offtrack, time_out=False)

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type='generator', terrain_generator=gen, max_init_terrain_level=0),
      entities={'robot': robot_cfg},
      sensors=tuple(sensors),
      spec_fn=F._initial_field_pose,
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
    curriculum={},
    decimation=8,
    episode_length_s=10.0,
    sim=T.SimulationCfg(
      mujoco=T.MujocoCfg(
        timestep=0.0025, iterations=20, ls_iterations=10,
        integrator='implicitfast', gravity=(0.0, 0.0, -T.G),
      ),
      njmax=600, nconmax=128, contact_sensor_maxmatch=128,
    ),
    seed=seed,
  )
  if mode == 'student':
    cfg.observations['student_prop'].terms['leg_pos'].func = WC.periodic_joint_pos
  return cfg
