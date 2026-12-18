"""Stage 2: Official AME-2 Online-Mapping Perceptive Student (PPO + Distillation + Rep Alignment).

Implements Official AME-2 Sec IV-C & IV-D4:
  - Frozen Stage 1 privileged ground-truth-map Teacher (AME2TeacherPolicy)
  - Frozen Stage 0 NeuralElevationMapper embedded inside deployable AMEPolicy
  - Optional blind self-righting specialist embedded into AMEPolicy.right_head
  - Shared asymmetric 16-expert MoE Multi-Head Critic (AME2MoECritic)
  - Strict observation isolation: Student receives ONLY onboard 925-D noisy
    proprioception + online delayed Mid-360/ToF map (with random 0..65% cell
    dropout and partial/complete map mix) + driving command.
  - Phase 2a (warm-up): PPO surrogate loss disabled; pure action distillation
    + map embedding representation MSE alignment while warming up the Critic.
  - Phase 2b (joint): Multi-Head PPO + action distillation + map embedding
    representation MSE alignment on recurrent 25-step chunks.

Outputs standard deployable ``perceived-unified-1`` (arch='ame') checkpoints
compatible with ONNX export, evaluation, rollout, and interactive driving.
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
from torch.nn import functional as F
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from scripts.train_ame2_teacher import HEAD_WEIGHTS, multi_head_gae_with_bootstrap
from tasks.field_arena import write
from wheelleg import ame2_course as AC, ame2_rmuc_env as AR, ame2_teacher as AT, righting as R
from wheelleg.ame import AMEPolicy
from wheelleg.ame2_utils import CHUNK, build_actor, embed_recovery, save_ckpt
from wheelleg.ame2_teacher import (
  AME2MoECritic,
  NUM_HEADS,
  extract_cmd_6d,
  extract_critic_priv,
  extract_gt_map,
  extract_teacher_proprio,
  load_ame2_teacher,
)


def apply_student_map_aug(
  student_map: torch.Tensor,
  gt_map: torch.Tensor,
  *,
  complete_prob: float = 0.15,
  max_drop: float = 0.75,
  tof_drop_prob: float = 0.0,
) -> torch.Tensor:
  """Official AME-2 Sec IV-D4 student map augmentation (partial/complete mix + cell dropout)."""
  out = student_map.clone()
  n = out.shape[0]
  dev = out.device
  m = out[:, :675].view(n, 3, 9, 25)

  use_full = torch.zeros(n, dtype=torch.bool, device=dev)
  # Subset of envs receive complete map (encourages map reuse over revisited terrain)
  if complete_prob > 0.0:
    use_full = torch.rand(n, device=dev) < complete_prob
    if bool(use_full.any()):
      m[use_full] = gt_map[use_full]

  # Random per-env 0..max_drop cell dropout on ~50% of remaining envs (simulates heavy LiDAR loss)
  if max_drop > 0.0:
    apply_drop = ((torch.rand(n, device=dev) < 0.50) & (~use_full)).float().view(n, 1, 1, 1)
    drop_p = torch.rand(n, 1, 1, 1, device=dev) * max_drop * apply_drop
    keep = (torch.rand(n, 1, 9, 25, device=dev) > drop_p).float()
    m = m * keep

  out[:, :675] = m.reshape(n, 675)
  # Optional random ToF zone dropout (set dropped zones to far/1.0) so policy never over-relies on ToF
  if tof_drop_prob > 0.0:
    t_apply = ((torch.rand(n, device=dev) < tof_drop_prob) & (~use_full)).float().view(n, 1)
    t_drop = torch.rand(n, 1, device=dev) * 0.45 * t_apply
    t_mask = torch.rand(n, 64, device=dev) < t_drop
    out[:, 675:] = torch.where(t_mask, torch.ones_like(out[:, 675:]), out[:, 675:])
  return out


def student_joint_loss(
  net: AMEPolicy,
  raw: torch.Tensor,
  h0: torch.Tensor,
  valid: torch.Tensor,
  act_s: torch.Tensor,
  old_lp: torch.Tensor,
  adv: torch.Tensor,
  act_t: torch.Tensor,
  mlat_mem_t: torch.Tensor,
  mlat_cmd_t: torch.Tensor,
  *,
  std: float,
  use_ppo: bool,
  clip_eps: float,
  act_weight: float,
  rep_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
  """Compute Official AME-2 Sec IV-C joint student objective on recurrent chunks."""
  mu_s, spd_s, _, mlat_mem_s, mlat_cmd_s = net(raw, h0, return_latents=True)
  v = valid.float()
  v_sum = v.sum().clamp_min(1.0)

  # 1. Action distillation loss (SmoothL1 against privileged AME-2 Teacher)
  act_err = F.smooth_l1_loss(mu_s, act_t, beta=0.15, reduction='none').mean(dim=-1)
  l_act = (act_err * v).sum() / v_sum

  # Auxiliary speed head calibration (keeps 7th ONNX output clean)
  cmd_spd = raw[..., 919] * 3.6
  l_spd = (F.smooth_l1_loss(spd_s, cmd_spd, beta=0.3, reduction='none') * v).sum() / v_sum

  # 2. Representation alignment loss (MSE on AME-2 spatial attention embeddings)
  rep_mem = (mlat_mem_s - mlat_mem_t).square().mean(dim=-1)
  rep_cmd = (mlat_cmd_s - mlat_cmd_t).square().mean(dim=-1)
  l_rep = ((rep_mem + rep_cmd) * v).sum() / v_sum

  # 3. Multi-Head PPO surrogate loss (disabled during Phase 2a warm-up)
  l_ppo = torch.zeros_like(l_act)
  kl_val = 0.0
  if use_ppo:
    inv_var = 1.0 / (std * std)
    new_lp = -0.5 * ((act_s - mu_s.float()).square() * inv_var).sum(dim=-1)
    log_r = (new_lp - old_lp).clamp(-8.0, 8.0)
    ratio = torch.exp(log_r)
    kl_val = float((((ratio - 1.0) - log_r) * v).sum().item() / v_sum.item())
    s1 = ratio * adv
    s2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    l_ppo = -(torch.minimum(s1, s2) * v).sum() / v_sum

  total = l_ppo + act_weight * l_act + rep_weight * l_rep + 0.05 * l_spd
  metrics = dict(
    loss=float(total.detach()),
    l_ppo=float(l_ppo.detach()),
    l_act=float(l_act.detach()),
    l_rep=float(l_rep.detach()),
    kl=kl_val,
  )
  return total, metrics


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--teacher', type=Path, required=True, help='Stage 1 ame2-teacher-1 checkpoint')
  p.add_argument('--mapper', type=Path, required=True, help='Stage 0 NeuralElevationMapper checkpoint')
  p.add_argument('--recovery', type=Path, default=Path('checkpoints/self_righting_actor.pt'),
                 help='blind self-righting specialist to embed (pass empty string to skip)')
  p.add_argument('--init', type=Path, default=None, help='optional AMEPolicy checkpoint to resume from')
  p.add_argument('--out', type=Path, required=True)
  p.add_argument('--envs', type=int, default=160)
  p.add_argument('--rmuc-envs', type=int, default=96, help='parallel envs on real RMUC2027 field (0 disables)')
  p.add_argument('--iters', type=int, default=2000)
  p.add_argument('--warmup-iters', type=int, default=300, help='Phase 2a pure distillation + rep alignment iters')
  p.add_argument('--chunks', type=int, default=2, help='25-step chunks per env per iter (2 => 50 steps)')
  p.add_argument('--epochs', type=int, default=4)
  p.add_argument('--batch-chunks', type=int, default=128)
  p.add_argument('--lr', type=float, default=3.5e-4)
  p.add_argument('--ppo-lr', type=float, default=1.2e-4)
  p.add_argument('--act-weight', type=float, default=1.5)
  p.add_argument('--act-weight-end', type=float, default=0.25)
  p.add_argument('--rep-weight', type=float, default=0.40)
  p.add_argument('--rep-weight-end', type=float, default=0.15)
  p.add_argument('--std-start', type=float, default=0.18)
  p.add_argument('--std-end', type=float, default=0.08)
  p.add_argument('--clip', type=float, default=0.18)
  p.add_argument('--target-kl', type=float, default=0.015)
  p.add_argument('--seed', type=int, default=4302)
  p.add_argument('--smoke', action='store_true')
  a = p.parse_args()

  if a.smoke:
    a.envs = min(a.envs, 12)
    a.rmuc_envs = min(a.rmuc_envs, 6)
    a.iters = 2
    a.warmup_iters = 1
    a.chunks = 1
    a.epochs = 1
    a.batch_chunks = 8
  if a.envs < 6 or a.rmuc_envs < 0 or a.iters < 1:
    p.error('--envs must be at least 6, --rmuc-envs >= 0, and --iters positive')
  if not torch.cuda.is_available():
    p.error('Stage 2 AME-2 Student training requires a CUDA GPU')

  torch.set_num_threads(4)
  torch.set_float32_matmul_precision('high')
  torch.manual_seed(a.seed)
  np.random.seed(a.seed)
  a.out.mkdir(parents=True, exist_ok=True)
  dev = torch.device('cuda:0')

  # Load frozen Stage 1 Teacher + warm-started asymmetric MoE Critic
  teacher, critic = load_ame2_teacher(a.teacher, dev, with_critic=True)
  teacher.eval().requires_grad_(False)
  critic.to(dev)

  # Build deployable AMEPolicy Student and embed frozen Stage 0 NeuralElevationMapper + recovery
  net: AMEPolicy = build_actor(dev)
  if a.init is not None:
    ck = torch.load(a.init, map_location=dev, weights_only=True)
    net.load_state_dict(ck['actor'])
  mck = torch.load(a.mapper, map_location=dev, weights_only=True)
  net.neural_mapper.load_state_dict(mck['state_dict'], strict=True)
  net.has_neural_mapper.fill_(1.0)
  net.neural_mapper.requires_grad_(False)
  if a.recovery and str(a.recovery).strip() and a.recovery.is_file():
    embed_recovery(net, a.recovery)
  net.right_head.requires_grad_(False)
  net.rev_map_proj.requires_grad_(False)
  net.rev_head.requires_grad_(False)

  train_params = [p for p in net.parameters() if p.requires_grad]
  opt_s = torch.optim.AdamW(train_params, lr=a.lr, weight_decay=1e-4)
  opt_c = torch.optim.AdamW(critic.parameters(), lr=3.0e-4, weight_decay=1e-4)

  # Start across all difficulty levels 0..9 (Teacher already solved the entire curriculum)
  cfg = AC.config('student', a.envs, a.seed, eval_mode=False, max_init_level=AC.NUM_ROWS - 1)
  env = ManagerBasedRlEnv(cfg=cfg, device=str(dev))
  wenv = RslRlVecEnvWrapper(env, clip_actions=1.5)

  rmuc_env = None
  rmuc_wenv = None
  if a.rmuc_envs > 0:
    rmuc_cfg = AR.config('student', a.rmuc_envs, a.seed + 901, eval_mode=False)
    rmuc_env = ManagerBasedRlEnv(cfg=rmuc_cfg, device=str(dev))
    rmuc_wenv = RslRlVecEnvWrapper(rmuc_env, clip_actions=1.5)

  try:
    obs_c, _ = wenv.reset()
    tracker = AC.CourseTracker(env)
    tw: AC.UnifiedDriveCommand = env.command_manager.get_term('twist')
    obs_r = None
    rmuc_tracker = None
    tw_r = None
    if rmuc_wenv is not None:
      obs_r, _ = rmuc_wenv.reset()
      rmuc_tracker = AR.RMUCTracker(rmuc_env)
      tw_r = rmuc_env.command_manager.get_term('twist')

    n_c = a.envs
    n_r = a.rmuc_envs
    n = n_c + n_r
    h = torch.zeros(net.num_layers, n, net.hidden, device=dev)

    t_h = a.chunks * CHUNK
    best_score = -1e9
    log = []
    t_start = time.perf_counter()
    lr_cur = a.lr
    gt_map_c, gz_c, rough_c = extract_gt_map(env)
    gt_map_r, gz_r, rough_r = extract_gt_map(rmuc_env) if rmuc_env is not None else (None, None, None)

    for it in range(1, a.iters + 1):
      in_warmup = it <= a.warmup_iters
      if it == a.warmup_iters + 1:
        # Reset Adam state cleanly on Phase 2a -> Phase 2b transition to avoid stale momentum KL spikes
        lr_cur = a.ppo_lr
        opt_s = torch.optim.AdamW(train_params, lr=lr_cur, weight_decay=1e-4)

      # Schedule DAgger mixing beta (Phase 2a only), std, and distillation weights
      if in_warmup:
        wf = (it - 1) / max(1, a.warmup_iters)
        beta = max(0.05, 0.95 - 0.90 * wf)
        std_cur = a.std_start
        act_w = a.act_weight
        rep_w = a.rep_weight
      else:
        pf = (it - a.warmup_iters - 1) / max(1, a.iters - a.warmup_iters)
        beta = 0.0
        std_cur = a.std_start + (a.std_end - a.std_start) * pf
        act_w = a.act_weight + (a.act_weight_end - a.act_weight) * pf
        rep_w = a.rep_weight + (a.rep_weight_end - a.rep_weight) * pf

      net.eval(); critic.eval()
      choose_teacher = torch.rand(n, device=dev) < beta

      # Rollout storage (chunk-aligned)
      raw_list, h0_list, valid_list = [], [], []
      act_s_list, lp_list = [], []
      act_t_list, mem_t_list, cmd_t_list = [], [], []
      prop_c_list, map_c_list, cmd_c_list, priv_c_list = [], [], [], []
      val_list, rew_list, done_list, to_list = [], [], [], []

      ovt_count = 0
      ep_count = 0
      vx_err_sum = 0.0
      roll_abs_sum = 0.0

      with torch.inference_mode():
        for c_i in range(a.chunks):
          h0_list.append(h.half().clone())  # [2, N, 384]
          crossed = torch.zeros(n, dtype=torch.bool, device=dev)
          for _ in range(CHUNK):
            # Privileged inputs (strictly for Teacher & asymmetric Critic)
            prop_tc = extract_teacher_proprio(env, gz_c, tracker.prev_action)
            cmd_c = extract_cmd_6d(env)
            priv_c = extract_critic_priv(env, rough_c, tracker.air_time, tw.max_dx / AC.FINISH_DX, cmd_c[:, 0] * 3.6)

            if rmuc_env is not None:
              prop_tr = extract_teacher_proprio(rmuc_env, gz_r, rmuc_tracker.prev_action)
              cmd_r = extract_cmd_6d(rmuc_env)
              priv_r = extract_critic_priv(rmuc_env, rough_r, rmuc_tracker.air_time, tw_r.metrics['corridor_progress'], cmd_r[:, 0] * 3.6)
              prop_t = torch.cat((prop_tc, prop_tr), dim=0)
              gt_map = torch.cat((gt_map_c, gt_map_r), dim=0)
              cmd = torch.cat((cmd_c, cmd_r), dim=0)
              priv = torch.cat((priv_c, priv_r), dim=0)
              s_prop = torch.cat((obs_c['student_prop'], obs_r['student_prop']), dim=0)
              s_map_raw = torch.cat((obs_c['student_map'], obs_r['student_map']), dim=0)
              extra_s = torch.cat((
                torch.cat((R.right_obs(env), R.right_obs(rmuc_env)), dim=0),
                cmd,
              ), dim=1)
            else:
              prop_t, gt_map, cmd, priv = prop_tc, gt_map_c, cmd_c, priv_c
              s_prop = obs_c['student_prop']
              s_map_raw = obs_c['student_map']
              extra_s = torch.cat((R.right_obs(env), cmd), dim=1)

            # Public onboard inputs ONLY (strict observation isolation for Student!)
            s_map = apply_student_map_aug(s_map_raw, gt_map, tof_drop_prob=0.25)
            raw_s = net.pack_obs(s_prop, s_map, extra_s)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
              mu_t, mlat_mem_t, mlat_cmd_t = teacher(prop_t, gt_map, cmd, return_latents=True)
              val = critic(prop_t, gt_map, cmd, priv)
              mu_s_bt, _, h = net(raw_s[:, None], h)

            mu_t = mu_t.float().clamp(-1.5, 1.5)
            mu_s = mu_s_bt[:, 0].float()
            if in_warmup:
              act_sample = mu_s.clamp(-1.5, 1.5)
              lp = torch.zeros(n, device=dev)
              exec_act = torch.where(choose_teacher[:, None], mu_t, act_sample)
            else:
              eps = torch.randn_like(mu_s)
              act_sample = mu_s + std_cur * eps
              lp = -0.5 * eps.square().sum(dim=-1)
              exec_act = act_sample.clamp(-1.5, 1.5)

            raw_list.append(raw_s.half())
            valid_list.append(~crossed)
            act_s_list.append(act_sample)
            lp_list.append(lp)
            act_t_list.append(mu_t)
            mem_t_list.append(mlat_mem_t.float().half())
            cmd_t_list.append(mlat_cmd_t.float().half())
            prop_c_list.append(prop_t)
            map_c_list.append(gt_map.half())
            cmd_c_list.append(cmd)
            priv_c_list.append(priv)
            val_list.append(val.float())

            obs_c, _, done_c, _ = wenv.step(exec_act[:n_c])
            gt_map_c, gz_c, rough_c = extract_gt_map(env)
            ovt_c = env.termination_manager.get_term('overturn')
            nan_c = env.termination_manager.get_term('nan')
            to_c = env.termination_manager.time_outs
            rew_c = tracker.step_rewards(gz_c, rough_c, ovt_c, nan_c, done_c, gt_map=gt_map_c)
            if bool(done_c.any()):
              tracker.reset(done_c.bool().nonzero().flatten())

            if rmuc_wenv is not None:
              obs_r, _, done_r, _ = rmuc_wenv.step(exec_act[n_c:])
              gt_map_r, gz_r, rough_r = extract_gt_map(rmuc_env)
              ovt_r = rmuc_env.termination_manager.get_term('overturn')
              nan_r = rmuc_env.termination_manager.get_term('nan')
              to_r = rmuc_env.termination_manager.time_outs
              rew_r = rmuc_tracker.step_rewards(gz_r, rough_r, ovt_r, nan_r, done_r, gt_map=gt_map_r)
              if bool(done_r.any()):
                rmuc_tracker.reset(done_r.bool().nonzero().flatten())
              rew = torch.cat((rew_c, rew_r), dim=0)
              d = torch.cat((done_c.bool(), done_r.bool()), dim=0)
              to = torch.cat((to_c.bool(), to_r.bool()), dim=0)
              ovt = torch.cat((ovt_c | nan_c, ovt_r | nan_r), dim=0)
              r_c = env.scene['robot'].data
              r_r = rmuc_env.scene['robot'].data
              gy_all = torch.cat((r_c.projected_gravity_b[:, 1], r_r.projected_gravity_b[:, 1]), dim=0)
              vx_all = torch.cat((r_c.root_link_lin_vel_b[:, 0], r_r.root_link_lin_vel_b[:, 0]), dim=0)
            else:
              rew, d, to = rew_c, done_c.bool(), to_c.bool()
              ovt = ovt_c | nan_c
              r_c = env.scene['robot'].data
              gy_all = r_c.projected_gravity_b[:, 1]
              vx_all = r_c.root_link_lin_vel_b[:, 0]

            rew_list.append(rew)
            done_list.append(d)
            to_list.append(to)

            ovt_count += int(ovt.sum().item())
            ep_count += int(d.sum().item())
            roll_abs_sum += float(gy_all.abs().mean().item())
            vx_err_sum += float((vx_all - cmd[:, 0] * 3.6).abs().mean().item())

            if bool(d.any()):
              d_ids = d.nonzero().flatten()
              h[:, d, :] = 0.0
              crossed |= d
              choose_teacher[d] = torch.rand(len(d_ids), device=dev) < beta

        # Bootstrap terminal value V(s_T)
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

      rew_t = torch.stack(rew_list)    # [T, N, 4]
      val_t = torch.stack(val_list)    # [T, N, 4]
      done_t = torch.stack(done_list)  # [T, N]
      to_t = torch.stack(to_list)      # [T, N]
      adv_t, ret_t = multi_head_gae_with_bootstrap(rew_t, val_t, last_val, done_t, to_t)

      # Pack into [C, CHUNK, ...] where C = a.chunks * N
      def _pack(seq):
        x = torch.stack(seq)  # [T, N, ...]
        return x.view(a.chunks, CHUNK, n, *x.shape[2:]).permute(0, 2, 1, *range(3, x.ndim + 1)).reshape(a.chunks * n, CHUNK, *x.shape[2:])

      c_raw = _pack(raw_list)
      c_h0 = torch.stack(h0_list).permute(0, 2, 1, 3).reshape(a.chunks * n, 2, net.hidden)
      c_val_m = _pack(valid_list)
      c_act_s = _pack(act_s_list)
      c_lp = _pack(lp_list)
      c_adv = _pack(adv_t.unbind(0))
      c_act_t = _pack(act_t_list)
      c_mem_t = _pack(mem_t_list)
      c_cmd_t = _pack(cmd_t_list)

      # Normalize advantages on valid steps
      vm = c_val_m.float()
      v_adv = c_adv[c_val_m]
      if len(v_adv) > 1:
        c_adv = (c_adv - v_adv.mean()) / v_adv.std().clamp_min(1e-5)

      # ---- Update Student Actor (Official AME-2 Joint Loss) ----
      net.train()
      n_chunks_tot = a.chunks * n
      mb = min(a.batch_chunks, n_chunks_tot)
      m_acc = dict(loss=[], l_ppo=[], l_act=[], l_rep=[], kl=[])
      for _ in range(a.epochs):
        epoch_kls = []
        perm = torch.randperm(n_chunks_tot, device=dev)
        for ix in perm.split(mb):
          with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            loss, met = student_joint_loss(
              net,
              c_raw[ix].float(),
              c_h0[ix].float().transpose(0, 1).contiguous(),
              c_val_m[ix],
              c_act_s[ix],
              c_lp[ix],
              c_adv[ix],
              c_act_t[ix],
              c_mem_t[ix].float(),
              c_cmd_t[ix].float(),
              std=std_cur,
              use_ppo=not in_warmup,
              clip_eps=a.clip,
              act_weight=act_w,
              rep_weight=rep_w,
            )
          opt_s.zero_grad(set_to_none=True)
          loss.backward()
          nn.utils.clip_grad_norm_(train_params, 1.0)
          opt_s.step()
          for k, v in met.items():
            m_acc[k].append(v)
          epoch_kls.append(met['kl'])

        if not in_warmup:
          mean_ekl = float(np.mean(epoch_kls))
          if mean_ekl > a.target_kl * 2.0:
            lr_cur = max(2.5e-5, lr_cur / 1.35)
          elif mean_ekl < a.target_kl * 0.5:
            lr_cur = min(2.0e-4, lr_cur * 1.10)
          for pg in opt_s.param_groups:
            pg['lr'] = lr_cur
          if mean_ekl > a.target_kl * 4.0:
            break

      # ---- Update Shared Asymmetric MoE Critic ----
      critic.train()
      f_prop = torch.stack(prop_c_list).reshape(-1, AT.TEACHER_PROP_DIM)
      f_map = torch.stack(map_c_list).reshape(-1, 3, 9, 25)
      f_cmd = torch.stack(cmd_c_list).reshape(-1, AT.TEACHER_CMD_DIM)
      f_priv = torch.stack(priv_c_list).reshape(-1, AT.CRITIC_PRIV_DIM)
      f_ret = ret_t.reshape(-1, NUM_HEADS)
      f_v_old = val_t.reshape(-1, NUM_HEADS)
      c_mb = max(64, len(f_prop) // 8)
      for _ in range(2):
        for ix in torch.randperm(len(f_prop), device=dev).split(c_mb):
          with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            vp = critic(f_prop[ix], f_map[ix].float(), f_cmd[ix], f_priv[ix]).float()
          vc = f_v_old[ix] + (vp - f_v_old[ix]).clamp(-0.5, 0.5)
          v_loss = torch.maximum((vp - f_ret[ix]).square(), (vc - f_ret[ix]).square()).mean()
          opt_c.zero_grad(set_to_none=True)
          v_loss.backward()
          nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
          opt_c.step()

      # ---- Logging & checkpointing ----
      if a.smoke or it == 1 or it % 20 == 0 or it == a.iters:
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
        act_loss = float(np.mean(m_acc['l_act']))
        rep_loss = float(np.mean(m_acc['l_rep']))
        score = (
          1.5 * min(mean_lvl, 5.5)
          + 8.0 * ema_sr
          + (5.0 * rmuc_sr if tw_r is not None else 0.0)
          - 6.0 * ovt_rate
          - 2.0 * mean_vx_err
          - 0.30 * mean_roll_deg
          - 1.5 * act_loss
        )
        fps = int(it * t_h * n / max(1e-3, time.perf_counter() - t_start))
        entry = dict(
          it=it,
          phase='warmup' if in_warmup else 'joint',
          fps=fps,
          lr=round(lr_cur, 6),
          beta=round(beta, 3),
          std=round(std_cur, 3),
          l_act=round(act_loss, 5),
          l_rep=round(rep_loss, 5),
          kl=round(float(np.mean(m_acc['kl'])), 5),
          mean_lvl=round(mean_lvl, 3),
          track_lvls=track_lvls,
          ema_sr=round(ema_sr, 3),
          rmuc_sr=round(rmuc_sr, 3),
          ovt_rate=round(ovt_rate, 4),
          vx_err=round(mean_vx_err, 3),
          roll_deg=round(mean_roll_deg, 2),
          score=round(score, 4),
          smoke=a.smoke,
        )
        log.append(entry)
        write(a.out / 'train.json', log)
        print(entry, flush=True)

        if not all(torch.isfinite(p).all() for p in net.parameters()):
          raise FloatingPointError(f'Nonfinite parameters in Stage 2 Student at iter {it}')

        if a.smoke or it % 50 == 0 or it == a.iters:
          save_ckpt(a.out / 'latest.pt', net, it, 'ame2_student')
        if a.smoke or (not in_warmup and score > best_score) or (it == a.warmup_iters and best_score < -1e8):
          best_score = score
          save_ckpt(a.out / 'best.pt', net, it, 'ame2_student')
  finally:
    wenv.close()
    if rmuc_wenv is not None:
      rmuc_wenv.close()


if __name__ == '__main__':
  main()
