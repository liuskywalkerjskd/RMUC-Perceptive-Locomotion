"""Unified Gate Evaluation Suite for Stage 1 AME-2 Teacher and Stage 2 Student.

Evaluates either a Stage 1 privileged ground-truth-map Teacher (``ame2-teacher-1``)
or a Stage 2 deployable perceptive AME-2 Student (``perceived-unified-1``) across
all acceptance pillars before advancing stages:
  1. Full-difficulty (level=9) 8-track chained obstacle transitions & flat
     bidirectional agility (``ame2_course``)
  2. RMUC six-route arena evaluation at 3.6 m/s (``Arena``)
  3. Sustained 0..+-18 deg lateral camber roll leveling (``CamberLanesArena``)
  4. Optional 75% cell-dropout robustness check for perceptive students
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['WL_CONTINUOUS_HIPS'] = '1'
os.environ['WL_ITER_OFFSET'] = '0'

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from tasks.camber_tasks import CamberLanesArena, SustainedCamberLeveling, summarize_camber
from tasks.field_arena import Arena, ROUTES, jitter, write
from wheelleg import ame2_course as AC, ame2_teacher as AT, righting as R
from wheelleg.ame2_teacher import (
  AME2TeacherRuntime,
  extract_cmd_6d,
  is_ame2_teacher_checkpoint,
)
from wheelleg.unified import load as load_unified


@torch.inference_mode()
def eval_course(ckpt: Path, envs: int, seed: int, level: int = AC.NUM_ROWS - 1, seconds: float = 12.0, dropout: float = 0.0):
  """Evaluate chained obstacle transitions & bidirectional agility at fixed difficulty."""
  is_teacher = is_ame2_teacher_checkpoint(ckpt)
  mode = 'teacher' if is_teacher else 'student'
  cfg = AC.config(mode, envs, seed, eval_mode=True, max_init_level=level)
  cfg.terminations.pop('out_of_terrain_bounds', None)
  env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  wenv = RslRlVecEnvWrapper(env, clip_actions=1.5)
  try:
    # Pin every env to the requested difficulty level across all 8 tracks evenly
    terrain = env.scene.terrain
    cols = torch.arange(envs, device=env.device) % AC.NUM_TRACKS
    rows = torch.full((envs,), level, dtype=torch.long, device=env.device)
    terrain.terrain_types[:] = cols
    terrain.terrain_levels[:] = rows
    terrain.env_origins[:] = terrain.terrain_origins[rows, cols]

    obs, _ = wenv.reset()
    tw: AC.UnifiedDriveCommand = env.command_manager.get_term('twist')
    if is_teacher:
      pol = AME2TeacherRuntime(ckpt, env)
    else:
      pol = load_unified(str(ckpt), env)
      pol.reset()

    n = envs
    dev = env.device
    failed = torch.zeros(n, dtype=torch.bool, device=dev)
    max_dx = torch.zeros(n, device=dev)
    vx_err_acc = torch.zeros(n, device=dev)
    roll_acc = torch.zeros(n, device=dev)
    pitch_acc = torch.zeros(n, device=dev)
    steps_acc = torch.zeros(n, device=dev)
    n_steps = round(seconds / env.step_dt)

    for _ in range(n_steps):
      cmd = extract_cmd_6d(env)
      req = cmd[:, 0] * 3.6
      if is_teacher:
        act = pol.action(None, req)
      else:
        s_map = obs['student_map']
        if dropout > 0.0:
          s_map = s_map.clone()
          m = s_map[:, :675].view(n, 3, 9, 25)
          keep = (torch.rand(n, 1, 9, 25, device=dev) > dropout).float()
          s_map[:, :675] = (m * keep).reshape(n, 675)
        extra = torch.cat((R.right_obs(env), cmd), dim=1)
        raw = pol.net.pack_obs(obs['student_prop'], s_map, extra)
        mu, _, pol.h = pol.net(raw[:, None], pol.h)
        act = mu[:, 0].clamp(-1.5, 1.5)

      obs, _, done, _ = wenv.step(act)
      r = env.scene['robot'].data
      ovt = env.termination_manager.get_term('overturn') | env.termination_manager.get_term('nan')
      active = ~failed
      dx = r.root_link_pos_w[:, 0] - terrain.env_origins[:, 0]
      max_dx = torch.where(active, torch.maximum(max_dx, dx), max_dx)
      vx_err_acc += active.float() * (r.root_link_lin_vel_b[:, 0] - req).abs()
      roll_acc += active.float() * r.projected_gravity_b[:, 1].abs().clamp(max=1.0).asin() * (180.0 / math.pi)
      pitch_acc += active.float() * r.projected_gravity_b[:, 0].abs().clamp(max=1.0).asin() * (180.0 / math.pi)
      steps_acc += active.float()
      failed |= ovt
      d = done.bool()
      if bool(d.any()):
        if is_teacher:
          pol.reset(d.nonzero().flatten())
        else:
          pol.h[:, d, :] = 0.0

    per_track = {}
    for k, name in enumerate(AC.TRACK_NAMES):
      mask = cols == k
      if not bool(mask.any()):
        continue
      surv = float((~failed[mask]).float().mean().item())
      prog = float((max_dx[mask] / AC.FINISH_DX).clamp(0.0, 1.0).mean().item())
      done_rate = float(((~failed[mask]) & (max_dx[mask] >= 0.75 * AC.FINISH_DX)).float().mean().item())
      vx_err = float((vx_err_acc[mask] / steps_acc[mask].clamp_min(1.0)).mean().item())
      roll_d = float((roll_acc[mask] / steps_acc[mask].clamp_min(1.0)).mean().item())
      pitch_d = float((pitch_acc[mask] / steps_acc[mask].clamp_min(1.0)).mean().item())
      per_track[name] = dict(
        surv=round(surv, 4),
        complete=round(done_rate if k > 0 else surv, 4),
        progress=round(prog, 4),
        vx_err=round(vx_err, 3),
        roll_deg=round(roll_d, 2),
        pitch_deg=round(pitch_d, 2),
      )

    summary = dict(
      level=level,
      dropout=dropout,
      mean_surv=round(float(np.mean([v['surv'] for v in per_track.values()])), 4),
      mean_complete=round(float(np.mean([v['complete'] for v in per_track.values()])), 4),
      mean_vx_err=round(float(np.mean([v['vx_err'] for v in per_track.values()])), 3),
      mean_roll_deg=round(float(np.mean([v['roll_deg'] for v in per_track.values()])), 2),
      tracks=per_track,
    )
    return summary
  finally:
    wenv.close()


@torch.inference_mode()
def eval_rmuc_routes(ckpt: Path, per_route: int, seed: int):
  """Evaluate on the RMUC six-route practice arena at 3.6 m/s."""
  rt = np.tile(np.arange(len(ROUTES)), per_route)
  off = jitter(np.random.default_rng(seed), len(rt))
  arena = Arena(ckpt, len(rt), seed, manual=True)
  try:
    arena.low.reset()
    rec = arena.run(rt, off, seed)
  finally:
    arena.w.close()
  rows = {}
  for i, route in enumerate(ROUTES):
    take = rt == i
    passed = int(rec['success'][take].sum())
    failed = int(rec['failed'][take].sum())
    rows[route.name] = dict(passed=passed, failed=failed, timeout=per_route - passed - failed)
  total = len(rt)
  passed_tot = int(rec['success'].sum())
  return dict(passed=passed_tot, total=total, rate=round(passed_tot / total, 4), routes=rows)


@torch.inference_mode()
def eval_camber(ckpt: Path, envs: int, seed: int):
  """Evaluate sustained 0..+-18 deg side-slope roll leveling using WC.CONTRACT interface."""
  from mjlab.terrains import TerrainEntityCfg
  from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
  from tasks.camber_tasks import CamberLanesTerrainCfg, LANE_W, SLAB_THICK, SLOPE_LANES_DEG
  from wheelleg.env import WHEEL_BODIES
  from wheelleg import modes as MD, student as ST, wall_course as WC

  is_teacher = is_ame2_teacher_checkpoint(ckpt)
  cfg = ST.student_env_cfg(play=True)
  WC.install_interface(cfg)
  gen = TerrainGeneratorCfg(
    size=(48.0, 50.0), border_width=0.0, num_rows=1, num_cols=1, curriculum=False,
    sub_terrains={'camber_lanes': CamberLanesTerrainCfg()}, add_lights=False,
  )
  cfg.scene.terrain = TerrainEntityCfg(terrain_type='generator', terrain_generator=gen, max_init_terrain_level=0)
  cfg.scene.num_envs = envs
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

  arena = CamberLanesArena.__new__(CamberLanesArena)
  arena.e = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  arena.w = RslRlVecEnvWrapper(arena.e, clip_actions=1.5)
  arena.r = arena.e.scene['robot']
  arena.tw = arena.e.command_manager.get_term('twist')
  arena.dev = arena.e.device
  arena.wb_ids = arena.r.find_bodies(WHEEL_BODIES, preserve_order=True)[0]
  n_lanes = len(SLOPE_LANES_DEG)
  arena.lane_y = np.array([(i - 0.5 * (n_lanes - 1)) * LANE_W for i in range(n_lanes)], dtype=np.float32)
  arena.lane_z = np.zeros(n_lanes, dtype=np.float32)
  for i, sdeg in enumerate(SLOPE_LANES_DEG):
    if abs(sdeg) > 1e-3:
      rad = math.radians(abs(sdeg))
      z_c = 0.5 * (LANE_W - 0.3) * math.tan(rad) - 0.5 * SLAB_THICK * math.cos(rad) + 0.03
      arena.lane_z[i] = z_c + 0.5 * SLAB_THICK / math.cos(rad)
  try:
    if is_teacher:
      pol = AME2TeacherRuntime(ckpt, arena.e)
    else:
      pol = load_unified(str(ckpt), arena.e)
    scl = SustainedCamberLeveling(arena)
    return summarize_camber(scl.run(pol, seed + 1, eval_mode=True, seconds=6.0, warm_h=None, warm_prob=0.0))
  finally:
    arena.close()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--ckpt', type=Path, required=True)
  p.add_argument('--out', type=Path, required=True)
  p.add_argument('--course-envs', type=int, default=64)
  p.add_argument('--per-route', type=int, default=8)
  p.add_argument('--camber-envs', type=int, default=36)
  p.add_argument('--level', type=int, default=AC.NUM_ROWS - 1)
  p.add_argument('--seed', type=int, default=2027)
  p.add_argument('--smoke', action='store_true')
  a = p.parse_args()

  if a.smoke:
    a.course_envs = 8
    a.per_route = 1
    a.camber_envs = 9

  is_teacher = is_ame2_teacher_checkpoint(a.ckpt)
  result = dict(
    checkpoint=str(a.ckpt),
    role='ame2_teacher' if is_teacher else 'ame2_student',
    course=eval_course(a.ckpt, a.course_envs, a.seed, level=a.level, seconds=2.0 if a.smoke else 12.0),
    rmuc_routes=eval_rmuc_routes(a.ckpt, a.per_route, a.seed),
    camber=eval_camber(a.ckpt, a.camber_envs, a.seed),
  )
  if not is_teacher and not a.smoke:
    result['course_drop75'] = eval_course(a.ckpt, a.course_envs, a.seed + 7, level=a.level, seconds=12.0, dropout=0.75)

  a.out.parent.mkdir(parents=True, exist_ok=True)
  write(a.out, result)
  print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
  main()
