"""Stage 0: Official AME-2 Offline Neural Elevation Mapper training.

Samples randomized robot poses directly over both the unified 8-track AME-2
curriculum terrain and the RMUC practice field using pure kinematic MuJoCo-Warp
forward + raycasting (NO physics stepping), synthesizes delayed sparse Mid-360
+ front 8x8 ToF observations with noise/occlusion/dropout augmentation, and
supervises ``NeuralElevationMapper`` against exact two-layer ground truth
``(gt_hi, gt_lo)`` via calibrated Gaussian NLL + under-beam SmoothL1.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['WL_CONTINUOUS_HIPS'] = '1'
os.environ['WL_ITER_OFFSET'] = '0'

import numpy as np
import torch
from torch.nn import functional as F
from mjlab.envs import ManagerBasedRlEnv

from tasks.field_arena import write
from wheelleg import ame2_course as AC, ame2_teacher as AT, field as F_ENV, wall_course as WC
from wheelleg.ame import NeuralElevationMapper
from wheelleg.student import map_obs, tof_obs


def _euler_to_quat(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  cr, sr = (0.5 * roll).cos(), (0.5 * roll).sin()
  cp, sp = (0.5 * pitch).cos(), (0.5 * pitch).sin()
  cy, sy = (0.5 * yaw).cos(), (0.5 * yaw).sin()
  return torch.stack((
    cr * cp * cy + sr * sp * sy,
    sr * cp * cy - cr * sp * sy,
    cr * sp * cy + sr * cp * sy,
    cr * cp * sy - sr * sp * cy,
  ), dim=-1)


@torch.inference_mode()
def sample_kinematic_dataset(
  env: ManagerBasedRlEnv,
  batches: int,
  seq_len: int,
  seed: int,
  *,
  course_mode: bool,
) -> torch.Tensor:
  """Collect [M, 739 + 450] = (raw_map(675), tof(64), gt_hi(225), gt_lo(225)) without physics."""
  dev = env.device
  n = env.num_envs
  robot = env.scene['robot']
  skill = env.command_manager.get_term('skill')
  perc = skill.perc
  rng = torch.Generator(device=dev).manual_seed(seed)

  samples = []
  dt = env.step_dt
  for b in range(batches):
    # Randomize starting kinematic poses across all difficulty rows & track positions
    if course_mode:
      terrain = env.scene.terrain
      rows = torch.randint(0, AC.NUM_ROWS, (n,), device=dev, generator=rng)
      cols = torch.arange(n, device=dev) % AC.NUM_TRACKS
      origins = terrain.terrain_origins[rows, cols]
      x = origins[:, 0] + torch.empty(n, device=dev).uniform_(-0.5, AC.FINISH_DX, generator=rng)
      y = origins[:, 1] + torch.empty(n, device=dev).uniform_(-1.6, 1.6, generator=rng)
      z = origins[:, 2] + torch.empty(n, device=dev).uniform_(0.22, 0.58, generator=rng)
      yaw = torch.empty(n, device=dev).uniform_(-math.pi, math.pi, generator=rng)
    else:
      # RMUC practice field: cover full playable arena bounds [-13, 13] x [-7.5, 7.5]
      x = torch.empty(n, device=dev).uniform_(-12.5, 12.5, generator=rng)
      y = torch.empty(n, device=dev).uniform_(-7.2, 7.2, generator=rng)
      z = torch.empty(n, device=dev).uniform_(0.24, 0.72, generator=rng)
      yaw = torch.empty(n, device=dev).uniform_(-math.pi, math.pi, generator=rng)

    roll = torch.empty(n, device=dev).uniform_(-0.30, 0.30, generator=rng)
    pitch = torch.empty(n, device=dev).uniform_(-0.35, 0.35, generator=rng)
    vx = torch.empty(n, device=dev).uniform_(-1.5, 3.6, generator=rng)
    wz = torch.empty(n, device=dev).uniform_(-2.5, 2.5, generator=rng)

    perc.reset(torch.arange(n, device=dev))
    # First snap robot height safely above terrain at (x, y) using fwd_scan
    pose = torch.zeros(n, 7, device=dev)
    pose[:, 0], pose[:, 1], pose[:, 2] = x, y, z + 0.6
    pose[:, 3:7] = _euler_to_quat(roll, pitch, yaw)
    robot.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    env.sim.sense()
    _, gz, _ = AT.extract_gt_map(env)
    # 80% normal driving clearance (ensures up_scan sees beam undersides), 20% airborne jump apexes
    air = torch.rand(n, device=dev, generator=rng) < 0.20
    c_drive = torch.empty(n, device=dev).uniform_(0.22, 0.36, generator=rng)
    c_air = torch.empty(n, device=dev).uniform_(0.36, 0.65, generator=rng)
    clearance = torch.where(air, c_air, c_drive)
    z = (gz + clearance).clamp(-0.2, 1.8)

    # Advance kinematically for seq_len frames so delayed ring buffer fills naturally
    for step in range(seq_len):
      x = x + vx * yaw.cos() * dt
      y = y + vx * yaw.sin() * dt
      yaw = yaw + wz * dt
      pose[:, 0], pose[:, 1], pose[:, 2] = x, y, z
      pose[:, 3:7] = _euler_to_quat(roll, pitch, yaw)
      robot.write_root_link_pose_to_sim(pose)
      env.sim.forward()
      env.sim.sense()
      perc.update(dt)
      gt_map, gz, _ = AT.extract_gt_map(env)
      # Keep height tracking terrain surface smoothly while allowing airborne poses
      z = (gz + clearance).clamp(-0.2, 1.8)
      # Record after ring buffer has passed latency_steps (60 ms)
      if step >= perc.cfg.latency_steps + 2 and (step % 2 == 0 or step == seq_len - 1):
        m = map_obs(env)         # [N, 675]
        t = tof_obs(env)         # [N, 64]
        gt_hi = gt_map[:, 0].flatten(1)  # [N, 225]
        gt_lo = gt_map[:, 1].flatten(1)  # [N, 225]
        samples.append(torch.cat((m, t, gt_hi, gt_lo), dim=1).half().cpu())
  return torch.cat(samples, dim=0)


def mapper_loss(
  mapper: NeuralElevationMapper,
  batch: torch.Tensor,
  *,
  augment: bool,
  generator: torch.Generator | None = None,
) -> torch.Tensor:
  """Supervised Gaussian NLL on gt_hi + SmoothL1 on under-beam gt_lo."""
  clean = batch[:, :675].view(-1, 3, 9, 25)
  tof = batch[:, 675:739]
  gt_hi = batch[:, 739:964].view(-1, 9, 25)
  gt_lo = batch[:, 964:1189].view(-1, 9, 25)

  m = clean
  if augment:
    b = m.shape[0]
    dev = m.device
    # Official AME-2 Sec V-B2 augmentations: random dropout, occlusion crops, cell height noise
    drop_p = 0.75 * torch.rand(b, 1, 1, 1, device=dev, generator=generator)
    keep = (torch.rand(b, 1, 9, 25, device=dev, generator=generator) > drop_p).float()
    # Random rectangular shadow occlusion behind obstacles on 40% of samples
    occ = torch.ones(b, 1, 9, 25, device=dev)
    use_occ = torch.rand(b, device=dev, generator=generator) < 0.40
    if bool(use_occ.any()):
      k_ids = use_occ.nonzero().flatten()
      c0 = torch.randint(8, 22, (len(k_ids),), device=dev, generator=generator)
      cols = torch.arange(25, device=dev)[None, :]
      mask_x = (cols < c0[:, None]).float()[:, None, None, :]
      occ[k_ids] = mask_x
    keep = keep * occ
    noise = (torch.rand(b, 2, 9, 25, device=dev, generator=generator) * 2.0 - 1.0) * 0.015
    m_hi_lo = (clean[:, :2] + noise).clamp(-0.5, 0.5) * keep
    m_k = clean[:, 2:3] * keep
    m = torch.cat((m_hi_lo, m_k), dim=1)
    # Mild ToF dropout/noise
    tof_keep = (torch.rand_like(tof) > 0.05).float()
    tof = torch.where(tof_keep > 0.5, (tof + torch.randn_like(tof) * 0.01).clamp(0.0, 1.0), torch.ones_like(tof))

  pred, _ = mapper(m, tof, None)
  hi, lo, logvar = pred.unbind(1)
  nll = 0.5 * ((hi - gt_hi).square() * (-logvar).exp() + logvar)
  # Emphasize overhang/under-beam cells where gt_lo < gt_hi - 0.03
  overhang_w = torch.where(gt_lo < gt_hi - 0.03, 2.5, 1.0)
  lo_loss = (F.smooth_l1_loss(lo, gt_lo, beta=0.04, reduction='none') * overhang_w).mean()
  return nll.mean() + 0.60 * lo_loss


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--out', type=Path, required=True)
  p.add_argument('--envs', type=int, default=256)
  p.add_argument('--course-batches', type=int, default=32)
  p.add_argument('--field-batches', type=int, default=24)
  p.add_argument('--seq-len', type=int, default=14)
  p.add_argument('--epochs', type=int, default=30)
  p.add_argument('--batch', type=int, default=256)
  p.add_argument('--lr', type=float, default=1.2e-3)
  p.add_argument('--seed', type=int, default=4301)
  p.add_argument('--smoke', action='store_true')
  a = p.parse_args()

  if a.smoke:
    a.envs = min(a.envs, 12)
    a.course_batches = 2
    a.field_batches = 1
    a.seq_len = 8
    a.epochs = 2
    a.batch = 16
  if a.envs < 6:
    p.error('--envs must be at least 6')
  if not torch.cuda.is_available():
    p.error('Offline neural mapper raycasting requires a CUDA GPU')

  torch.set_num_threads(4)
  torch.set_float32_matmul_precision('high')
  torch.manual_seed(a.seed)
  np.random.seed(a.seed)
  a.out.mkdir(parents=True, exist_ok=True)
  dev = torch.device('cuda:0')

  datasets = []
  # 1. Sample from unified 8-track AME-2 curriculum terrain (all 10 difficulty levels)
  cfg_c = AC.config('student', a.envs, a.seed, eval_mode=True, max_init_level=AC.NUM_ROWS - 1)
  env_c = ManagerBasedRlEnv(cfg=cfg_c, device=str(dev))
  try:
    env_c.reset()
    d_course = sample_kinematic_dataset(env_c, a.course_batches, a.seq_len, a.seed + 1, course_mode=True)
    datasets.append(d_course)
    print(f'Collected {len(d_course):,} offline mapper frames from ame2_course', flush=True)
  finally:
    env_c.close()

  # 2. Sample from RMUC practice field (with exact up_scan for beams)
  cfg_f = F_ENV.field_env_cfg(spawn=(0.0, 0.0, 0.35), edge_speed=0.0)
  WC.install_interface(cfg_f)
  AT.attach_up_scan(cfg_f)
  cfg_f.scene.num_envs = a.envs
  cfg_f.seed = a.seed + 2
  env_f = ManagerBasedRlEnv(cfg=cfg_f, device=str(dev))
  try:
    env_f.reset()
    d_field = sample_kinematic_dataset(env_f, a.field_batches, a.seq_len, a.seed + 2, course_mode=False)
    datasets.append(d_field)
    print(f'Collected {len(d_field):,} offline mapper frames from RMUC field', flush=True)
  finally:
    env_f.close()

  data = torch.cat(datasets, dim=0)
  perm = torch.randperm(len(data))
  n_val = max(1, len(data) // 10)
  val_idx = perm[:n_val]
  trn_idx = perm[n_val:]

  mapper = NeuralElevationMapper().to(dev)
  opt = torch.optim.AdamW(mapper.parameters(), lr=a.lr, weight_decay=1e-4)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.05)

  best_val = float('inf')
  log = []
  for epoch in range(1, a.epochs + 1):
    mapper.train()
    order = trn_idx[torch.randperm(len(trn_idx))]
    trn_losses = []
    for idx in order.split(a.batch):
      xb = data[idx].to(dev, dtype=torch.float32)
      loss = mapper_loss(mapper, xb, augment=True)
      opt.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(mapper.parameters(), 2.0, error_if_nonfinite=True)
      opt.step()
      trn_losses.append(float(loss.detach()))
    sched.step()

    mapper.eval()
    with torch.inference_mode():
      val_gen = torch.Generator(device=dev).manual_seed(a.seed + 99)
      val_clean = sum(
        len(idx) * float(mapper_loss(mapper, data[idx].to(dev, dtype=torch.float32), augment=False))
        for idx in val_idx.split(a.batch)
      ) / len(val_idx)
      val_aug = sum(
        len(idx) * float(mapper_loss(mapper, data[idx].to(dev, dtype=torch.float32), augment=True, generator=val_gen))
        for idx in val_idx.split(a.batch)
      ) / len(val_idx)

    score = 0.5 * (val_clean + val_aug)
    entry = dict(
      epoch=epoch,
      train_loss=round(float(np.mean(trn_losses)), 5),
      val_clean=round(val_clean, 5),
      val_aug=round(val_aug, 5),
      score=round(score, 5),
      samples=int(len(data)),
      smoke=a.smoke,
    )
    log.append(entry)
    print(entry, flush=True)
    write(a.out / 'train.json', log)
    if score < best_val:
      best_val = score
      tmp = a.out / 'mapper.tmp'
      torch.save(dict(state_dict=mapper.state_dict(), epoch=epoch, validation_loss=score), tmp)
      tmp.replace(a.out / 'mapper.pt')

  # Verify finite weights
  mck = torch.load(a.out / 'mapper.pt', map_location='cpu', weights_only=True)
  if not all(torch.isfinite(v).all() for v in mck['state_dict'].values()):
    raise FloatingPointError('Nonfinite weights in offline neural mapper')
  print(f'Saved Stage 0 NeuralElevationMapper: {a.out / "mapper.pt"} (best={best_val:.5f})', flush=True)


if __name__ == '__main__':
  main()
