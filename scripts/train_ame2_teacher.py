"""Stage 1: Official AME-2 Privileged Ground-Truth-Map Teacher RL.

Trains ``AME2TeacherPolicy`` (with the exact same AME2MapEncoder geometry as
deployable ``AMEPolicy``) and asymmetric 16-expert ``AME2MoECritic`` using
Multi-Head GAE PPO across all 8 continuous-transition curriculum tracks
(4096 parallel envs default on RTX 4090, ~90k env-steps/s).

Zero real sensors (no Mid-360/ToF raytracing) and zero hand-crafted jump phase
machines: agile jumping, chained obstacle transitions, sustained camber roll
leveling, and fast bidirectional driving emerge directly from ground-truth
elevation geometry, terrain-aware shaping, and EMA-gated difficulty curriculum.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['WL_CONTINUOUS_HIPS'] = '1'
os.environ['WL_ITER_OFFSET'] = '0'

import numpy as np
import torch
from torch import nn
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from tasks.field_arena import write
from wheelleg import ame2_course as AC, ame2_rmuc_env as AR, ame2_teacher as AT
from wheelleg.ame2_teacher import (
  AME2MoECritic,
  AME2TeacherPolicy,
  NUM_HEADS,
  extract_cmd_6d,
  extract_critic_priv,
  extract_gt_map,
  extract_teacher_proprio,
  load_ame2_teacher,
  save_ame2_teacher,
)

HEAD_WEIGHTS = (1.0, 1.40, 1.20, 0.45)  # (vel, task, balance, smooth)


def multi_head_gae_with_bootstrap(
  rewards: torch.Tensor,
  values: torch.Tensor,
  last_values: torch.Tensor,
  dones: torch.Tensor,
  timeouts: torch.Tensor,
  gamma: float = 0.99,
  lam: float = 0.95,
  weights: tuple[float, ...] = HEAD_WEIGHTS,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Multi-Head GAE with exact bootstrap for rollout truncation & time_out resets."""
  t_len, n_envs, k = rewards.shape
  adv = torch.zeros_like(rewards)
  last = torch.zeros(n_envs, k, device=rewards.device, dtype=rewards.dtype)
  # True terminal stops bootstrap; time_out bootstraps using V(s_t)
  true_done = (dones & ~timeouts).float().unsqueeze(-1)
  done_any = dones.float().unsqueeze(-1)
  for t in reversed(range(t_len)):
    next_v = values[t + 1] if t + 1 < t_len else last_values
    # For time_out steps, keep value bootstrap from current value estimate
    boot_v = torch.where(timeouts[t].unsqueeze(-1), values[t], next_v)
    delta = rewards[t] + gamma * (1.0 - true_done[t]) * boot_v - values[t]
    last = delta + gamma * lam * (1.0 - done_any[t]) * last
    adv[t] = last
  returns = adv + values

  w = torch.as_tensor(weights, device=rewards.device, dtype=rewards.dtype).view(1, 1, k)
  mean = adv.mean(dim=(0, 1), keepdim=True)
  std = adv.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
  adv_comb = ((adv - mean) / std * w).sum(dim=-1)
  return adv_comb, returns


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--out', type=Path, required=True)
  p.add_argument('--envs', type=int, default=1536)
  p.add_argument('--rmuc-envs', type=int, default=512, help='parallel envs on real RMUC2027 field (0 disables)')
  p.add_argument('--iters', type=int, default=2000)
  p.add_argument('--steps', type=int, default=24, help='rollout horizon per env per iteration')
  p.add_argument('--epochs', type=int, default=3)
  p.add_argument('--mini-batches', type=int, default=24)
  p.add_argument('--lr', type=float, default=2.5e-4)
  p.add_argument('--target-kl', type=float, default=0.015)
  p.add_argument('--clip', type=float, default=0.20)
  p.add_argument('--entropy', type=float, default=0.008)
  p.add_argument('--min-std', type=float, default=0.0, help='optional initial std floor when resuming onto new terrain')
  p.add_argument('--seed', type=int, default=117)
  p.add_argument('--resume', type=Path, default=None)
  p.add_argument('--init-level', type=int, default=1)
  p.add_argument('--smoke', action='store_true')
  a = p.parse_args()

  if a.smoke:
    a.envs = min(a.envs, 12)
    a.rmuc_envs = min(a.rmuc_envs, 6)
    a.iters = 2
    a.steps = 8
    a.epochs = 1
    a.mini_batches = 2
  if a.envs < 6 or a.rmuc_envs < 0 or a.iters < 1:
    p.error('--envs must be at least 6, --rmuc-envs >= 0, and --iters positive')
  if not torch.cuda.is_available():
    p.error('Stage 1 AME-2 Teacher training requires a CUDA GPU')

  torch.set_num_threads(4)
  torch.set_float32_matmul_precision('high')
  torch.manual_seed(a.seed)
  np.random.seed(a.seed)
  a.out.mkdir(parents=True, exist_ok=True)
  dev = torch.device('cuda:0')

  cfg = AC.config('teacher', a.envs, a.seed, eval_mode=False, max_init_level=a.init_level)
  env = ManagerBasedRlEnv(cfg=cfg, device=str(dev))
  wenv = RslRlVecEnvWrapper(env, clip_actions=1.5)

  rmuc_env = None
  rmuc_wenv = None
  if a.rmuc_envs > 0:
    rmuc_cfg = AR.config('teacher', a.rmuc_envs, a.seed + 901, eval_mode=False)
    rmuc_env = ManagerBasedRlEnv(cfg=rmuc_cfg, device=str(dev))
    rmuc_wenv = RslRlVecEnvWrapper(rmuc_env, clip_actions=1.5)

  try:
    start_it = 0
    if a.resume is not None:
      actor, critic = load_ame2_teacher(a.resume, dev, with_critic=True)
      ck_meta = torch.load(a.resume, map_location='cpu', weights_only=False)
      start_it = int(ck_meta.get('iteration', 0))
      if a.min_std > 0.0:
        with torch.no_grad():
          actor.log_std.clamp_(min=math.log(a.min_std))
      print(f'Resumed Stage 1 Teacher from {a.resume} (iter={start_it}, std={actor.std.mean().item():.3f})', flush=True)
    else:
      actor = AME2TeacherPolicy().to(dev)
      critic = AME2MoECritic().to(dev)

    opt_a = torch.optim.AdamW(actor.parameters(), lr=a.lr, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=a.lr * 1.5, weight_decay=1e-4)
    lr_cur = a.lr

    wenv.reset()
    tracker = AC.CourseTracker(env)
    tw: AC.UnifiedDriveCommand = env.command_manager.get_term('twist')
    rmuc_tracker = None
    tw_r = None
    if rmuc_wenv is not None:
      rmuc_wenv.reset()
      rmuc_tracker = AR.RMUCTracker(rmuc_env)
      tw_r = rmuc_env.command_manager.get_term('twist')

    # Preallocate rollout buffers on GPU (zero per-step fragmentation)
    n_c = a.envs
    n_r = a.rmuc_envs
    t_h, n = a.steps, n_c + n_r
    buf_prop = torch.empty((t_h, n, AT.TEACHER_PROP_DIM), device=dev, dtype=torch.float32)
    buf_map = torch.empty((t_h, n, 3, 9, 25), device=dev, dtype=torch.float16)
    buf_cmd = torch.empty((t_h, n, AT.TEACHER_CMD_DIM), device=dev, dtype=torch.float32)
    buf_priv = torch.empty((t_h, n, AT.CRITIC_PRIV_DIM), device=dev, dtype=torch.float32)
    buf_act = torch.empty((t_h, n, AT.ACT_DIM), device=dev, dtype=torch.float32)
    buf_lp = torch.empty((t_h, n), device=dev, dtype=torch.float32)
    buf_mu = torch.empty((t_h, n, AT.ACT_DIM), device=dev, dtype=torch.float32)
    buf_std = torch.empty((t_h, n, AT.ACT_DIM), device=dev, dtype=torch.float32)
    buf_val = torch.empty((t_h, n, NUM_HEADS), device=dev, dtype=torch.float32)
    buf_rew = torch.empty((t_h, n, NUM_HEADS), device=dev, dtype=torch.float32)
    buf_done = torch.empty((t_h, n), device=dev, dtype=torch.bool)
    buf_to = torch.empty((t_h, n), device=dev, dtype=torch.bool)

    best_score = -1e9
    log = []
    t_start = time.perf_counter()
    total_iters = start_it + a.iters
    gt_map_c, gz_c, rough_c = extract_gt_map(env)
    gt_map_r, gz_r, rough_r = extract_gt_map(rmuc_env) if rmuc_env is not None else (None, None, None)

    for it in range(start_it + 1, total_iters + 1):
      actor.eval(); critic.eval()
      progress_frac = (it - 1) / max(1, total_iters)
      ovt_count = 0
      ep_count = 0
      roll_abs_sum = 0.0
      vx_err_sum = 0.0

      # ---- Rollout collection (course_env + optional real RMUC field env) ----
      with torch.inference_mode():
        for s in range(t_h):
          prop_c = extract_teacher_proprio(env, gz_c, tracker.prev_action)
          cmd_c = extract_cmd_6d(env)
          priv_c = extract_critic_priv(env, rough_c, tracker.air_time, tw.max_dx / AC.FINISH_DX, cmd_c[:, 0] * 3.6)

          if rmuc_env is not None:
            prop_r = extract_teacher_proprio(rmuc_env, gz_r, rmuc_tracker.prev_action)
            cmd_r = extract_cmd_6d(rmuc_env)
            priv_r = extract_critic_priv(rmuc_env, rough_r, rmuc_tracker.air_time, tw_r.metrics['corridor_progress'], cmd_r[:, 0] * 3.6)
            prop = torch.cat((prop_c, prop_r), dim=0)
            gt_map = torch.cat((gt_map_c, gt_map_r), dim=0)
            cmd = torch.cat((cmd_c, cmd_r), dim=0)
            priv = torch.cat((priv_c, priv_r), dim=0)
          else:
            prop, gt_map, cmd, priv = prop_c, gt_map_c, cmd_c, priv_c

          noisy_map = AC.apply_teacher_map_noise(gt_map, progress_frac)
          with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            act, lp, mu, std = actor.act_and_logprob(prop, noisy_map, cmd)
            val = critic(prop, gt_map, cmd, priv)

          buf_prop[s] = prop
          buf_map[s] = noisy_map.half()
          buf_cmd[s] = cmd
          buf_priv[s] = priv
          buf_act[s] = act
          buf_lp[s] = lp.float()
          buf_mu[s] = mu.float()
          buf_std[s] = std.float()
          buf_val[s] = val.float()

          act_clamped = act.clamp(-1.5, 1.5)
          _, _, done_c, _ = wenv.step(act_clamped[:n_c])
          gt_map_c, gz_c, rough_c = extract_gt_map(env)
          ovt_c = env.termination_manager.get_term('overturn')
          nan_c = env.termination_manager.get_term('nan')
          to_c = env.termination_manager.time_outs
          rew_c = tracker.step_rewards(gz_c, rough_c, ovt_c, nan_c, done_c, gt_map=gt_map_c)
          if bool(done_c.any()):
            tracker.reset(done_c.nonzero().flatten())

          if rmuc_wenv is not None:
            _, _, done_r, _ = rmuc_wenv.step(act_clamped[n_c:])
            gt_map_r, gz_r, rough_r = extract_gt_map(rmuc_env)
            ovt_r = rmuc_env.termination_manager.get_term('overturn')
            nan_r = rmuc_env.termination_manager.get_term('nan')
            to_r = rmuc_env.termination_manager.time_outs
            rew_r = rmuc_tracker.step_rewards(gz_r, rough_r, ovt_r, nan_r, done_r, gt_map=gt_map_r)
            if bool(done_r.any()):
              rmuc_tracker.reset(done_r.nonzero().flatten())
            rew = torch.cat((rew_c, rew_r), dim=0)
            done = torch.cat((done_c.bool(), done_r.bool()), dim=0)
            to = torch.cat((to_c.bool(), to_r.bool()), dim=0)
            ovt = torch.cat((ovt_c | nan_c, ovt_r | nan_r), dim=0)
            r_c = env.scene['robot'].data
            r_r = rmuc_env.scene['robot'].data
            gy_all = torch.cat((r_c.projected_gravity_b[:, 1], r_r.projected_gravity_b[:, 1]), dim=0)
            vx_all = torch.cat((r_c.root_link_lin_vel_b[:, 0], r_r.root_link_lin_vel_b[:, 0]), dim=0)
          else:
            rew, done, to = rew_c, done_c.bool(), to_c.bool()
            ovt = ovt_c | nan_c
            r_c = env.scene['robot'].data
            gy_all = r_c.projected_gravity_b[:, 1]
            vx_all = r_c.root_link_lin_vel_b[:, 0]

          buf_rew[s] = rew
          buf_done[s] = done
          buf_to[s] = to

          ovt_count += int(ovt.sum().item())
          ep_count += int(done.sum().item())
          roll_abs_sum += float(gy_all.abs().mean().item())
          vx_err_sum += float((vx_all - cmd[:, 0] * 3.6).abs().mean().item())

        # Bootstrap terminal value V(s_T) using already-extracted post-step gt_map
        prop_fc = extract_teacher_proprio(env, gz_c, tracker.prev_action)
        cmd_fc = extract_cmd_6d(env)
        priv_fc = extract_critic_priv(env, rough_c, tracker.air_time, tw.max_dx / AC.FINISH_DX, cmd_fc[:, 0] * 3.6)
        if rmuc_env is not None:
          prop_fr = extract_teacher_proprio(rmuc_env, gz_r, rmuc_tracker.prev_action)
          cmd_fr = extract_cmd_6d(rmuc_env)
          priv_fr = extract_critic_priv(rmuc_env, rough_r, rmuc_tracker.air_time, tw_r.metrics['corridor_progress'], cmd_fr[:, 0] * 3.6)
          prop_f = torch.cat((prop_fc, prop_fr), dim=0)
          gt_map_f = torch.cat((gt_map_c, gt_map_r), dim=0)
          cmd_f = torch.cat((cmd_fc, cmd_fr), dim=0)
          priv_f = torch.cat((priv_fc, priv_fr), dim=0)
        else:
          prop_f, gt_map_f, cmd_f, priv_f = prop_fc, gt_map_c, cmd_fc, priv_fc
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
          last_val = critic(prop_f, gt_map_f, cmd_f, priv_f).float()

      adv, ret = multi_head_gae_with_bootstrap(buf_rew, buf_val, last_val, buf_done, buf_to)

      # ---- Multi-Head PPO Update ----
      actor.train(); critic.train()
      total_n = t_h * n
      mb_size = min(6144, max(1, total_n // a.mini_batches))
      ent_coef = a.entropy * (1.0 - 0.65 * progress_frac)
      f_prop = buf_prop.reshape(total_n, -1)
      f_map = buf_map.reshape(total_n, 3, 9, 25)
      f_cmd = buf_cmd.reshape(total_n, -1)
      f_priv = buf_priv.reshape(total_n, -1)
      f_act = buf_act.reshape(total_n, -1)
      f_lp = buf_lp.reshape(total_n)
      f_mu = buf_mu.reshape(total_n, -1)
      f_std = buf_std.reshape(total_n, -1)
      f_adv = adv.reshape(total_n)
      f_ret = ret.reshape(total_n, NUM_HEADS)
      f_val = buf_val.reshape(total_n, NUM_HEADS)

      kls, alosses, vlosses = [], [], []
      for _ in range(a.epochs):
        epoch_kls = []
        perm = torch.randperm(total_n, device=dev)
        for ix in perm.split(mb_size):
          m_b = f_map[ix].float()
          with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            new_lp, ent, new_mu, new_std = actor.evaluate_actions(f_prop[ix], m_b, f_cmd[ix], f_act[ix])
            v_pred = critic(f_prop[ix], m_b, f_cmd[ix], f_priv[ix])

          new_lp_f = new_lp.float()
          new_mu_f = new_mu.float()
          new_std_f = new_std.float()

          # Exact Gaussian KL in fp32 for adaptive LR schedule
          with torch.no_grad():
            old_std = f_std[ix]
            kl = (
              torch.log(new_std_f / old_std)
              + (old_std.square() + (f_mu[ix] - new_mu_f).square()) / (2.0 * new_std_f.square())
              - 0.5
            ).sum(dim=-1).mean()
            kl_v = float(kl.item())
            kls.append(kl_v)
            epoch_kls.append(kl_v)

          ratio = torch.exp((new_lp_f - f_lp[ix]).clamp(-10.0, 10.0))
          adv_b = f_adv[ix]
          adv_b = (adv_b - adv_b.mean()) / (adv_b.std().clamp_min(1e-5))
          s1 = ratio * adv_b
          s2 = ratio.clamp(1.0 - a.clip, 1.0 + a.clip) * adv_b
          a_loss = -torch.minimum(s1, s2).mean() - ent_coef * ent.float().mean()

          v_clip = f_val[ix] + (v_pred.float() - f_val[ix]).clamp(-0.5, 0.5)
          v_loss = torch.maximum(
            (v_pred.float() - f_ret[ix]).square(),
            (v_clip - f_ret[ix]).square(),
          ).mean()

          opt_a.zero_grad(set_to_none=True)
          a_loss.backward()
          nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
          opt_a.step()

          opt_c.zero_grad(set_to_none=True)
          v_loss.backward()
          nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
          opt_c.step()

          alosses.append(float(a_loss.detach()))
          vlosses.append(float(v_loss.detach()))

        mean_ekl = float(np.mean(epoch_kls))
        if mean_ekl > a.target_kl * 2.0:
          lr_cur = max(4.0e-5, lr_cur / 1.35)
        elif mean_ekl < a.target_kl * 0.5:
          lr_cur = min(4.0e-4, lr_cur * 1.12)
        for pg in opt_a.param_groups:
          pg['lr'] = lr_cur
        if mean_ekl > a.target_kl * 4.0:
          break

      # ---- Logging & checkpointing ----
      if a.smoke or it == start_it + 1 or it % 25 == 0 or it == total_iters:
        terrain = env.scene.terrain
        levels = terrain.terrain_levels.float()
        types = terrain.terrain_types
        track_lvls = [
          round(float(levels[types == k].mean().item()), 2) if bool((types == k).any()) else 0.0
          for k in range(AC.NUM_TRACKS)
        ]
        mean_lvl = float(np.mean(track_lvls))
        ema_sr = float(tw.ema_success.mean().item())
        rmuc_sr = float(tw_r.ema_success.mean().item()) if tw_r is not None else 0.0
        mean_roll_deg = math.degrees(math.asin(min(1.0, roll_abs_sum / t_h)))
        mean_vx_err = vx_err_sum / t_h
        ovt_rate = ovt_count / max(1, ep_count)
        rew_heads = [round(float(buf_rew[:, :, k].sum(dim=0).mean().item()), 4) for k in range(NUM_HEADS)]
        # Cap mean_lvl at 5.5 in score so graduating Level 9 into uniform random replay (~5.5..6.5)
        # never penalizes polished late-training checkpoints.
        score = (
          1.5 * min(mean_lvl, 5.5)
          + 8.0 * ema_sr
          + (5.0 * rmuc_sr if tw_r is not None else 0.0)
          - 6.0 * ovt_rate
          - 2.0 * mean_vx_err
          - 0.30 * mean_roll_deg
          + 1.0 * rew_heads[0]
          + 1.0 * rew_heads[1]
          + 0.8 * rew_heads[2]
          + 2.0 * rew_heads[3]
        )
        fps = int((it - start_it) * t_h * n / max(1e-3, time.perf_counter() - t_start))
        entry = dict(
          it=it,
          fps=fps,
          lr=round(lr_cur, 6),
          kl=round(float(np.mean(kls)), 5),
          std=round(float(actor.std.mean().item()), 3),
          mean_lvl=round(mean_lvl, 3),
          track_lvls=track_lvls,
          ema_sr=round(ema_sr, 3),
          rmuc_sr=round(rmuc_sr, 3),
          ovt_rate=round(ovt_rate, 4),
          vx_err=round(mean_vx_err, 3),
          roll_deg=round(mean_roll_deg, 2),
          rew=rew_heads,
          score=round(score, 4),
          smoke=a.smoke,
        )
        log.append(entry)
        write(a.out / 'train.json', log)
        print(entry, flush=True)

        if not all(torch.isfinite(p).all() for p in list(actor.parameters()) + list(critic.parameters())):
          raise FloatingPointError(f'Nonfinite parameters in Stage 1 Teacher at iter {it}')

        if a.smoke or it % 100 == 0 or it == total_iters:
          save_ame2_teacher(a.out / 'latest.pt', actor, critic, iteration=it, metrics=entry)
        if a.smoke or score > best_score:
          best_score = score
          save_ame2_teacher(a.out / 'best.pt', actor, critic, iteration=it, metrics=entry)
  finally:
    wenv.close()
    if rmuc_wenv is not None:
      rmuc_wenv.close()


if __name__ == '__main__':
  main()
