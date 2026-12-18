"""Shared AME-2 training, checkpoint, and angle utilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from wheelleg.ame import AMEPolicy, MultiHeadCritic
from wheelleg.unified import FORMAT, Runtime

CHUNK = 25


def wrap(angle: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(angle), torch.cos(angle))


def periodic_joint_pos(env, asset_cfg):
  from mjlab.envs import mdp as env_mdp
  return wrap(env_mdp.joint_pos_rel(env, asset_cfg=asset_cfg))


def build_actor(dev) -> AMEPolicy:
  net = AMEPolicy().to(dev)
  # The mapper and recovery expert have separate objectives; keep them frozen during policy RL.
  net.neural_mapper.requires_grad_(False)
  net.right_head.requires_grad_(False)
  return net


def load_ame_models(path: str | Path, dev):
  ck = torch.load(path, map_location=dev, weights_only=True)
  if ck.get('format') != FORMAT or ck.get('arch') != 'ame':
    raise ValueError(f'{path}: expected an AME-2 checkpoint')
  net = build_actor(dev)
  net.load_state_dict(ck['actor'])
  critic = MultiHeadCritic().to(dev)
  if 'critic' in ck:
    critic.load_state_dict(ck['critic'])
  return net, critic


def save_ckpt(path: Path, net: AMEPolicy, it: int, stage: str, critic=None):
  ck = dict(format=FORMAT, arch='ame', stage=stage, actor=net.state_dict(), iteration=it)
  if critic is not None:
    ck['critic'] = critic.state_dict()
  tmp = path.with_suffix('.tmp')
  torch.save(ck, tmp)
  tmp.replace(path)


def smoke_result(a, net: AMEPolicy, stage: str, critic=None, **metrics):
  """Save a smoke-test update under the standard checkpoint contract."""
  from tasks.field_arena import write
  params = list(net.parameters()) + (list(critic.parameters()) if critic is not None else [])
  if not torch.stack([torch.isfinite(p).all() for p in params]).all():
    raise FloatingPointError(f'Nonfinite parameters in {stage}')
  entry = dict(smoke=True, task=stage, **metrics)
  write(a.out / 'train.json', [entry])
  print(entry, flush=True)
  save_ckpt(a.out / 'best.pt', net, 1, stage, critic)
  save_ckpt(a.out / 'latest.pt', net, 1, stage, critic)


@torch.no_grad()
def embed_recovery(actor: AMEPolicy, path: str | Path):
  """Copy the blind self-righting specialist into actor.right_head, converting wheel units."""
  state = torch.jit.load(str(path), map_location='cpu').state_dict()
  actor.right_obs_mean.copy_(state['obs_mean'])
  actor.right_obs_std.copy_(state['obs_std'])
  actor.right_head.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith('mlp.')})
  # Recovery specialist uses 45 rad/s per action unit; arena uses 48.
  actor.right_head[-1].weight[4:].mul_(45 / 48)
  actor.right_head[-1].bias[4:].mul_(45 / 48)
  actor.has_right_head.fill_(1)


class RecurrentPPOTrainer(Runtime):
  """Full-episode Recurrent PPO trainer used for frozen-backbone reverse-head fine-tuning."""
  collect = False

  def __init__(self, e, net, critic, std: float = 0.24):
    self.critic = critic
    self.multi_head = getattr(critic, 'num_heads_out', 1) > 1
    self.head_weights = (1.0, 1.0, 1.35, 0.50)
    self.std = std
    self.optimizing = False
    self._clear_ppo()
    super().__init__(e, net)

  def _clear_ppo(self):
    self.ppo_raw = []
    self.ppo_act = []
    self.ppo_lp = []
    self.ppo_val = []
    self.ppo_rew = []
    self.ppo_valid = []
    self.ppo_done = []
    self.ppo_h0 = []
    self.ppo_hv0 = []

  def reset(self):
    super().reset()
    if self.critic is not None:
      self.hv = torch.zeros(1, self.e.num_envs, 256, device=self.e.device)

  def step(self, obs, request, label, speed, valid):
    del label, speed
    raw = self.inputs(obs, request)
    if self.optimizing:
      if bool(valid.any()):
        if len(self.ppo_raw) % CHUNK == 0:
          self.ppo_h0.append(self.h.half().clone())
          self.ppo_hv0.append(self.hv.half().clone())
        mu, sp, self.h = self.net(raw[:, None], self.h)
        val, self.hv = self.critic(raw[:, None], self.hv)
        self.speed = sp[:, 0]
        eps = torch.randn_like(mu[:, 0]) * valid[:, None]
        act = mu[:, 0] + self.std * eps
        lp = -0.5 * eps.square().sum(1)
        self.ppo_raw.append(raw.half())
        self.ppo_act.append(act.detach())
        self.ppo_lp.append(lp.detach())
        self.ppo_val.append(val[:, 0, :].detach() if self.multi_head else val[:, 0, 0].detach())
        return act.clamp(-1.5, 1.5)
      mu, sp, self.h = self.net(raw[:, None], self.h)
      _, self.hv = self.critic(raw[:, None], self.hv)
      self.speed = sp[:, 0]
      return mu[:, 0].clamp(-1.5, 1.5)
    return self.action(obs, request)

  def observe(self, reward, active, done):
    if len(self.ppo_rew) == len(self.ppo_raw) and not bool(active.any()):
      return
    if self.multi_head and reward.ndim == 1:
      k = self.critic.num_heads_out
      reward = reward.unsqueeze(-1).expand(-1, k)
    self.ppo_rew.append(reward)
    self.ppo_valid.append(active)
    self.ppo_done.append(done)

  def ppo_update(self, opt, vopt, epochs: int = 4, batch_chunks: int = 192):
    if not self.ppo_raw or len(self.ppo_raw) != len(self.ppo_rew):
      raise RuntimeError(f'PPO collected {len(self.ppo_raw)} steps and {len(self.ppo_rew)} rewards')
    raw = torch.stack(self.ppo_raw)
    act = torch.stack(self.ppo_act)
    lp = torch.stack(self.ppo_lp)
    val = torch.stack(self.ppo_val)
    rew = torch.stack(self.ppo_rew)
    valid = torch.stack(self.ppo_valid)
    done = torch.stack(self.ppo_done)
    h0_list = self.ppo_h0
    hv0_list = self.ppo_hv0
    self._clear_ppo()

    t, n = rew.shape[:2]
    if self.multi_head:
      k = rew.shape[2]
      adv_h = torch.empty_like(rew)
      carry = torch.zeros(n, k, device=rew.device)
      future = torch.zeros(n, k, device=rew.device)
      for i in reversed(range(t)):
        keep = ((~done[i]) & valid[i]).float().unsqueeze(-1)
        carry = rew[i] - val[i] + 0.99 * keep * (future + 0.95 * carry)
        adv_h[i] = carry
        future = val[i]
      ret = val + adv_h
      w = torch.as_tensor(self.head_weights[:k], device=rew.device, dtype=rew.dtype).view(1, 1, k)
      v_adv = adv_h[valid]
      adv_norm = (adv_h - v_adv.mean(0, keepdim=True).unsqueeze(0)) / v_adv.std(0, keepdim=True).clamp_min(1e-3).unsqueeze(0)
      adv = (adv_norm * w).sum(-1)
    else:
      adv = torch.empty_like(rew)
      carry = torch.zeros(n, device=rew.device)
      future = torch.zeros(n, device=rew.device)
      for i in reversed(range(t)):
        keep = (~done[i]) & valid[i]
        carry = rew[i] - val[i] + 0.99 * keep.float() * (future + 0.95 * carry)
        adv[i] = carry
        future = val[i]
      ret = val + adv
      v_adv = adv[valid]
      adv = (adv - v_adv.mean()) / v_adv.std().clamp_min(1e-3)

    pad = (-t) % CHUNK
    def to_chunks(x):
      if pad:
        z = torch.zeros((pad,) + x.shape[1:], dtype=x.dtype, device=x.device)
        x = torch.cat((x, z), 0)
      c = x.shape[0] // CHUNK
      return x.view(c, CHUNK, n, *x.shape[2:]).transpose(1, 2).reshape(c * n, CHUNK, *x.shape[2:])

    c_raw, c_act, c_lp = to_chunks(raw), to_chunks(act), to_chunks(lp)
    c_ret, c_adv, c_val = to_chunks(ret), to_chunks(adv), to_chunks(valid)
    h0 = torch.stack(h0_list).permute(0, 2, 1, 3).reshape(-1, 2, self.net.hidden)
    hv0 = torch.stack(hv0_list).permute(0, 2, 1, 3).reshape(-1, 1, 256)

    keep_c = c_val.sum(1) > 1
    c_raw, c_act, c_lp, c_ret, c_adv, c_val, h0, hv0 = (
      c_raw[keep_c], c_act[keep_c], c_lp[keep_c], c_ret[keep_c],
      c_adv[keep_c], c_val[keep_c], h0[keep_c], hv0[keep_c],
    )
    m = len(c_raw)
    if not m:
      raise RuntimeError('PPO needs a sequence with at least two valid steps')
    kls = []
    target_kl = 0.015
    self.net.train()
    self.critic.train()
    for _ in range(epochs):
      perm = torch.randperm(m, device=c_raw.device)
      for ix in perm.split(batch_chunks):
        r_b = c_raw[ix].float()
        mask = c_val[ix].float()
        denom = mask.sum().clamp_min(1.0)
        hv_b = hv0[ix].float().transpose(0, 1).contiguous()
        vpred, _ = self.critic(r_b, hv_b)
        if self.multi_head:
          vloss = ((vpred - c_ret[ix]).square().mean(-1) * mask).sum() / denom
        else:
          vloss = ((vpred.squeeze(-1) - c_ret[ix]).square() * mask).sum() / denom
        vopt.zero_grad()
        vloss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        vopt.step()

        mu, _, _ = self.net(r_b, h0[ix].float().transpose(0, 1).contiguous())
        logr = -0.5 * ((c_act[ix] - mu) / self.std).square().sum(-1) - c_lp[ix]
        rat = logr.clamp(-10.0, 6.0).exp()
        surr = torch.minimum(rat * c_adv[ix], rat.clamp(0.8, 1.2) * c_adv[ix])
        aloss = -(surr * mask).sum() / denom + 0.0005 * (mu.square().mean(-1) * mask).sum() / denom
        kl = float((((rat - 1.0 - logr) * mask).sum() / denom).detach())
        kls.append(kl)
        if kl > target_kl * 2.0:
          for pg in opt.param_groups:
            pg['lr'] = max(8e-6, pg['lr'] / 1.5)
          if kl > target_kl * 4.0:
            continue
        elif kl < target_kl * 0.5:
          for pg in opt.param_groups:
            pg['lr'] = min(1.5e-4, pg['lr'] * 1.15)
        opt.zero_grad()
        aloss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.8)
        opt.step()
    self.net.eval()
    self.critic.eval()
    return float(np.mean(kls)) if kls else 0.0, int(c_val.sum().item())
