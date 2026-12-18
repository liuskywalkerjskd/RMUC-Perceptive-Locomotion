"""Freeze the forward policy and fit a gated reverse branch near obstacles."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from tasks.field_arena import Arena, place, write
from wheelleg import righting as R
from wheelleg.ame2_utils import RecurrentPPOTrainer, load_ame_models, save_ckpt, smoke_result


# (x, y, z, yaw_deg, jitter_xy, jitter_yaw_deg)
# Sample approaches with clear space to back away from the obstacle.
REV_ZONES = (
  (-9.78, -2.83, 0.35, -90.0, 0.30, 15.0),   # 0: exact spawn facing road wall (5.3m runway +y)
  (-9.78, -2.20, 0.35, -90.0, 0.30, 18.0),   # 1: road wall approach (4.7m runway +y)
  (-5.70, -2.40, 0.35,   0.0, 0.30, 15.0),   # 2: facing highland wall (6.5m runway -x)
  (-6.40, -2.20, 0.35,   0.0, 0.30, 15.0),   # 3: facing fortress stairs (5.8m runway -x)
  (-10.30, 2.70, 0.35, 180.0, 0.15, 18.0),   # 4: facing left perimeter wall upper (6.0m runway +x)
  (-10.30,-2.20, 0.35, 180.0, 0.15, 18.0),   # 5: facing left wall near road wall (5.0m runway +x)
  (-4.60,  3.10, 0.35,   0.0, 0.50, 20.0),   # 6: open plain facing east (6.0m runway -x)
  (-9.78, -1.60, 0.35, -90.0, 0.30, 15.0),   # 7: corridor facing south (4.1m runway +y)
)


def reverse_schedule(ids, seed):
  """Cover all four manoeuvres in small batches and rotate through zone pairs."""
  slot = (ids + seed * len(ids)) % (4 * len(REV_ZONES))
  regime = slot % 4
  zone = (slot // 4 + 3 * regime) % len(REV_ZONES)
  return zone, regime


class ObstacleReverse:
  """Direct reverse, W-approach-onto-obstacle -> instant S reverse, and reverse+steer."""

  def __init__(self, arena):
    self.a = arena
    self.dev = arena.dev
    self.n = arena.e.num_envs

  @torch.inference_mode()
  def run(self, pol, seed: int, mirror: bool = False, seconds: float = 4.6, eval_mode: bool = False):
    a = self.a; e = a.e; r = a.r.data; n = self.n; dt = e.step_dt; dev = self.dev
    rng = np.random.default_rng(seed)
    ten = lambda x: torch.as_tensor(x, device=dev, dtype=torch.float32)
    ids = torch.arange(n, device=dev)

    zone, regime = reverse_schedule(ids, seed)
    zone_idx = zone.cpu().numpy()
    # 4 sub-regimes:
    #   0: direct sustained reverse (-2.8 m/s) right in front of obstacle
    #   1: approach forward (+3.2..+3.6 m/s for 0.6-1.2s) toward/onto obstacle -> instant S (-2.8 m/s)
    #   2: approach forward (+2.4 m/s for 0.8s) -> brief stop (0.25s) -> reverse (-2.8 m/s)
    #   3: reverse (-2.4 m/s) + agile steering (±1.5 rad/s)

    xy_np = np.zeros((n, 2), dtype=np.float32)
    z_np = np.zeros(n, dtype=np.float32)
    yaw_np = np.zeros(n, dtype=np.float32)
    for i in range(n):
      x0, y0, z0, yd, jxy, jy = REV_ZONES[int(zone_idx[i])]
      rad = math.radians(yd)
      # For approach-then-reverse on non-road-wall zones, start slightly back if facing solid perimeter wall
      back = 0.45 if (int(regime[i]) in (1, 2) and int(zone_idx[i]) in (4, 5)) else 0.0
      if eval_mode:
        xy_np[i] = [x0 - back * math.cos(rad), y0 - back * math.sin(rad)]
        yaw_np[i] = rad
      else:
        xy_np[i] = [
          x0 - back * math.cos(rad) + rng.uniform(-jxy, jxy),
          y0 - back * math.sin(rad) + rng.uniform(-jxy, jxy),
        ]
        yaw_np[i] = math.radians(yd + rng.uniform(-jy, jy))
      z_np[i] = z0
    if mirror:
      xy_np = -xy_np
      yaw_np = yaw_np + math.pi

    obs = place(a, ten(xy_np), ten(z_np), ten(yaw_np), seed)
    pol.reset()

    rev_spd = torch.full((n,), -2.8, device=dev) if eval_mode else ten(rng.uniform(-3.0, -1.6, n))
    turn_rate = ten(np.where(rng.random(n) < 0.5, 1.0, -1.0) * (1.5 if eval_mode else rng.uniform(0.8, 2.2, n)))
    approach_t = torch.full((n,), 0.85, device=dev) if eval_mode else ten(rng.uniform(0.55, 1.25, n))

    phi = ten(yaw_np)
    fail = torch.zeros(n, dtype=torch.bool, device=dev)
    prev_act = torch.zeros(n, 6, device=dev)
    rl = getattr(pol, 'optimizing', False)

    rev_vx_sum = torch.zeros(n, device=dev)
    rev_steps = torch.zeros(n, device=dev)
    stall_steps = torch.zeros(n, device=dev)
    lunge_steps = torch.zeros(n, device=dev)
    wz_err_sq = torch.zeros(n, device=dev)
    wz_steps = torch.zeros(n, device=dev)

    total_steps = round(seconds / dt)
    settle_s = 0.50

    for k in range(total_steps):
      t = k * dt
      go = t >= settle_s
      active = ~fail
      req = torch.zeros(n, device=dev)

      if go:
        tg = t - settle_s
        m0 = regime == 0
        m1 = regime == 1
        m2 = regime == 2
        m3 = regime == 3
        req = torch.where(m0, rev_spd, req)
        req = torch.where(m1, torch.where(tg < approach_t, torch.full_like(req, 3.4), rev_spd), req)
        req = torch.where(
          m2,
          torch.where(tg < approach_t, torch.full_like(req, 2.4),
                      torch.where(tg < approach_t + 0.25, torch.zeros_like(req), rev_spd)),
          req,
        )
        req = torch.where(m3, rev_spd * 0.88, req)
        phi = torch.where(m3 & active, phi + turn_rate * dt, phi)

      req = torch.where(active, req, torch.zeros_like(req))
      a.tw.set_inputs(v_cmd=req, phi_g=phi, spin=False, sensor_yaw=phi)

      # Only record PPO transitions when in reverse mode (req < -0.25) so frozen forward steps add zero noise
      in_rev_cmd = active & go & (req < -0.25)
      if rl and hasattr(pol, 'step'):
        # Run policy; only apply exploration noise during reverse steps
        saved_opt = pol.optimizing
        if not bool(in_rev_cmd.any()):
          pol.optimizing = False
          act = pol.action(obs, req)
          pol.optimizing = saved_opt
        else:
          act = pol.step(obs, req, None, req, in_rev_cmd)
      else:
        act = pol.action(obs, req)

      obs, _, done, _ = a.w.step(act)

      up, wc, body, height, _, _ = R.measures(e)
      vx = r.root_link_lin_vel_b[:, 0]
      vy = r.root_link_lin_vel_b[:, 1]
      vz = r.root_link_lin_vel_w[:, 2]
      wz = r.root_link_ang_vel_b[:, 2]
      vx_tgt = a.tw.vel_command_b[:, 0]
      wz_tgt = a.tw.vel_command_b[:, 2]

      new_fail = active & (done.bool() | (up < 0.5))
      fail |= new_fail

      if go:
        alive = active & ~new_fail
        tg = t - settle_s
        steady_rev = alive & (vx_tgt < -1.0) & (
          ((regime == 0) & (tg >= 0.55) & (tg <= 2.35))
          | ((regime == 1) & (tg >= approach_t + 0.65) & (tg <= approach_t + 2.45))
          | ((regime == 2) & (tg >= approach_t + 0.85) & (tg <= approach_t + 2.65))
          | ((regime == 3) & (tg >= 0.55) & (tg <= 2.55))
        )
        rev_vx_sum += vx * steady_rev.float()
        rev_steps += steady_rev.float()
        stall_steps += (steady_rev & (vx > -1.2)).float()
        lunge_steps += (steady_rev & (vx > 0.05)).float()
        m3_rev = alive & (regime == 3) & (tg >= 0.40)
        wz_err_sq += (wz - wz_tgt).square() * m3_rev.float()
        wz_steps += m3_rev.float()

        if rl and bool(in_rev_cmd.any()):
          r_vx = (
            2.80 * torch.exp(-((vx - vx_tgt) / 0.40).square())
            + 2.20 * torch.exp(-((vx - vx_tgt) / 1.30).square())
            - 0.35 * (vx - vx_tgt).square().clamp(max=12.0)
            + 1.60 * (vx / vx_tgt.clamp_max(-1.0)).clamp(-0.5, 1.15)
            - 2.50 * vx.clamp(min=0.0)
          )
          r_wz = 2.00 * torch.exp(-((wz - wz_tgt) / 0.40).square()) - 0.14 * (wz - wz_tgt).square().clamp(max=16.0)
          r_up = 0.55 * up.clamp(0.0, 1.0).square() - 3.0 * (1.0 - up).clamp(min=0.0)
          gy = r.projected_gravity_b[:, 1]
          wx = r.root_link_ang_vel_b[:, 0]
          r_roll = 0.90 * torch.exp(-(gy / 0.06).square()) - 4.5 * gy.square().clamp(max=0.5) - 0.10 * wx.square().clamp(max=9.0)
          r_stab = (
            -0.30 * vy.square().clamp(max=4.0)
            - 0.40 * vz.square().clamp(max=4.0)
            - 0.65 * body.float()
            - 0.35 * (~wc.all(1)).float()
            - 3.5 * (height - 0.21).square().clamp(max=0.25)
          )
          r_smooth = -0.05 * (act - prev_act).square().mean(1)
          reward = 0.22 * (r_vx + r_wz + r_up + r_roll + r_stab + r_smooth) - 18.0 * new_fail.float()
          pol.observe(reward, in_rev_cmd, new_fail | (k + 1 == total_steps))
      prev_act = act.detach()
      if bool(fail.all()):
        break

    avg_vx = rev_vx_sum / rev_steps.clamp_min(1.0)
    stall = stall_steps / rev_steps.clamp_min(1.0)
    lunge = lunge_steps / rev_steps.clamp_min(1.0)
    wz_rmse = (wz_err_sq / wz_steps.clamp_min(1.0)).sqrt()
    return dict(
      surv=round(float((~fail).float().mean()), 4),
      avg_vx=round(float(avg_vx.mean()), 3),
      stall=round(float(stall.mean()), 4),
      lunge=round(float(lunge.mean()), 4),
      wz_rmse=round(float(wz_rmse.mean()), 3),
    )


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--init', type=Path, required=True)
  p.add_argument('--out', type=Path, required=True)
  p.add_argument('--smoke', action='store_true')
  p.add_argument('--envs', type=int, default=192)
  p.add_argument('--iters', type=int, default=80)
  p.add_argument('--lr', type=float, default=3.0e-4)
  p.add_argument('--std', type=float, default=0.24)
  p.add_argument('--seed', type=int, default=4902)
  a = p.parse_args()
  if a.smoke:
    a.iters = 1

  torch.manual_seed(a.seed); np.random.seed(a.seed)
  dev = torch.device('cuda:0')
  net, critic = load_ame_models(a.init, dev)
  # Enable decoupled reverse head and initialize gentle reverse wheel bias (only on fresh init)
  fresh_rev = float(net.has_rev_head.item()) < 0.5
  net.has_rev_head.fill_(1.0)
  if fresh_rev:
    with torch.no_grad():
      net.rev_head[-1].bias[4:6] = -0.45

  # Freeze ALL backbone / forward / self-righting / camber weights; train ONLY rev_head + rev_map_proj
  for p_param in net.parameters():
    p_param.requires_grad_(False)
  rev_params = list(net.rev_map_proj.parameters()) + list(net.rev_head.parameters())
  for p_param in rev_params:
    p_param.requires_grad_(True)
  print(f'Trainable reverse-head params: {sum(x.numel() for x in rev_params):,} (all forward/righting/camber weights frozen)', flush=True)

  # Reverse tracking has its own value function.
  from wheelleg.ame import MultiHeadCritic
  critic = MultiHeadCritic().to(dev)
  arena = Arena(a.init, a.envs, a.seed, manual=True)
  e = arena.e
  try:
    orev = ObstacleReverse(arena)
    pol = RecurrentPPOTrainer(e, net, critic=critic, std=a.std)

    a.out.mkdir(parents=True, exist_ok=True)
    ppo_opt = torch.optim.Adam(rev_params, lr=a.lr)
    vopt = torch.optim.Adam(critic.parameters(), lr=5e-4)

    best = -1e9; log = []
    for it in range(1, a.iters + 1):
      pol.std = a.std * (1.0 - 0.65 * (it - 1) / max(1, a.iters))
      pol.record_bc = False; pol.optimizing = True; pol._clear_ppo()
      orev.run(pol, a.seed + 1000 + it, mirror=(it % 2 == 0), seconds=2.8 if a.smoke else 4.6, eval_mode=False)
      kl, valid_steps = pol.ppo_update(ppo_opt, vopt, epochs=1 if a.smoke else 5, batch_chunks=64)

      if a.smoke:
        return smoke_result(a, net, 'reverse', critic, kl=kl, valid_steps=valid_steps)
      if it == 1 or it % 10 == 0 or it == a.iters:
        pol.record_bc = False; pol.optimizing = False; pol.net.eval()
        ev = orev.run(pol, 9401, mirror=False, seconds=4.6, eval_mode=True)
        rank = -2.5 * ev['avg_vx'] - 3.0 * ev['stall'] - 5.0 * ev['lunge'] + 3.0 * ev['surv'] - 0.6 * ev['wz_rmse']
        entry = dict(it=it, std=round(pol.std, 3), kl=round(kl, 4), **ev, rank=round(rank, 4))
        log.append(entry); write(a.out / 'train.json', log); print(entry, flush=True)
        save_ckpt(a.out / 'latest.pt', net, it, 'rev_head', critic=critic)
        if rank > best:
          best = rank; save_ckpt(a.out / 'best.pt', net, it, 'rev_head', critic=critic)
  finally:
    arena.w.close()


if __name__ == '__main__':
  main()
