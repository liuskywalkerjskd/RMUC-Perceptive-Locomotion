"""Shared headless/interactive RMUC2027 field driver setup for AME-2 policies."""
from __future__ import annotations

import os

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from wheelleg import ame2_teacher as AT, field as F, wall_course as WC
from wheelleg.unified import FORMAT, from_checkpoint


def field_driver(
  fast_teacher,
  ckpt,
  spawn,
  edge_speed,
  device='cuda:0',
  seed=None,
  manual_respawn=False,
  continuous_student=True,
  spawn_heading=0.0,
  *,
  num_envs=1,
  reset_base=None,
  terrain_scale=1.0,
  perimeter_walls=False,
):
  del fast_teacher, edge_speed, continuous_student
  artifact = torch.load(ckpt, map_location='cpu', weights_only=False)
  ame2_teacher = AT.is_ame2_teacher_checkpoint(artifact)
  unified = isinstance(artifact, dict) and artifact.get('format') == FORMAT and artifact.get('arch') == 'ame'
  if not (ame2_teacher or unified):
    raise ValueError(f'{ckpt}: expected an AME-2 student or AME-2 teacher checkpoint')

  os.environ['WL_CONTINUOUS_HIPS'] = '1'
  os.environ['WL_ITER_OFFSET'] = '0'
  cfg = F.field_env_cfg(spawn=spawn, edge_speed=0.0, perimeter_walls=perimeter_walls)
  cfg.commands['twist'].stabilize_sensor = True
  if ame2_teacher:
    AT.attach_up_scan(cfg)
  cfg.scene.num_envs = num_envs
  cfg.scene.terrain.terrain_generator.sub_terrains['rmuc2027'].vertical_scale = terrain_scale
  cfg.events['reset_base'].params['pose_range']['yaw'] = (spawn_heading, spawn_heading)
  if reset_base is not None:
    cfg.events['reset_base'].func = reset_base
    cfg.events['reset_base'].params = {}
  if seed is not None:
    cfg.seed = seed

  WC.install_interface(cfg)
  tw = cfg.commands['twist']
  tw.v_max = WC.SPEED
  tw.k_follow = WC.GAIN
  tw.wz_follow_max = WC.YAW_MAX
  tw.follow_ramp = WC.YAW_ACCEL
  tw.yaw_assist = 0.24
  sk = cfg.commands['skill']
  sk.trigger_source = 'perceived'
  sk.t_crouch = 0.16
  sk.t_push = 0.14
  sk.step_dz_range = (0.055, 0.46)
  sk.stationary_trigger_distance = 0.42

  if manual_respawn:
    cfg.terminations.pop('overturn')
    cfg.auto_reset = False

  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  wrapper = RslRlVecEnvWrapper(env, clip_actions=1.5)
  if ame2_teacher:
    policy = AT.AME2TeacherRuntime(ckpt, env)
  else:
    policy = from_checkpoint(artifact, env)
  return env, wrapper, policy
