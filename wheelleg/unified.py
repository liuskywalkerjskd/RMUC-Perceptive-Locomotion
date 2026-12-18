"""Runtime wrapper and checkpoint loader for deployable AME-2 perceptive policies."""
from __future__ import annotations

import torch

FORMAT = 'perceived-unified-1'


class Runtime:
  def __init__(self, e, net):
    self.e = e
    self.net = net
    self.tw = e.command_manager.get_term('twist')
    self.reset()

  def reset(self):
    layers = getattr(self.net, 'num_layers', 1)
    self.h = torch.zeros(layers, self.e.num_envs, self.net.hidden, device=self.e.device)

  def inputs(self, obs, request):
    from wheelleg.righting import right_obs
    tw = self.tw
    r = self.e.scene['robot'].data
    err = tw.phi_g - r.heading_w
    extra = torch.cat((
      right_obs(self.e),
      torch.stack((
        request / 3.6,
        err.sin(),
        err.cos(),
        tw.spin_btn.float(),
        tw.wz_cmd.clamp(-4.5, 4.5) / 5.0,
        (tw.mode == 2).float(),
      ), 1),
    ), 1)
    return self.net.pack_obs(obs['student_prop'], obs['student_map'], extra)

  def action(self, obs, request):
    x = self.inputs(obs, request)
    a, s, self.h = self.net(x[:, None], self.h)
    self.speed = s[:, 0]
    out = a[:, 0].clamp(-1.5, 1.5)
    ka = getattr(self.tw.cfg, 'yaw_assist', 0.0)
    if ka > 0.0:
      r = self.e.scene['robot'].data
      err_abs = torch.atan2((self.tw.phi_g - r.heading_w).sin(), (self.tw.phi_g - r.heading_w).cos()).abs()
      phi_dot_abs = getattr(self.tw, 'phi_dot', torch.zeros_like(err_abs)).abs()
      demand = torch.maximum((err_abs - 0.06) / 0.14, (phi_dot_abs - 0.15) / 0.35).clamp(0.0, 1.0)
      roll_safe = ((0.35 - r.projected_gravity_b[:, 1].abs()) / 0.15).clamp(0.0, 1.0)
      gate = ((-r.projected_gravity_b[:, 2] > 0.75) & (self.tw.mode == 0)).float() * demand * roll_safe
      du = (gate * ka * (self.tw.wz_cmd - r.root_link_ang_vel_b[:, 2])).clamp(-1.0, 1.0)
      out = out.clone()
      out[:, 4] = (out[:, 4] + du).clamp(-1.5, 1.5)
      out[:, 5] = (out[:, 5] - du).clamp(-1.5, 1.5)
    return out

  def __call__(self, obs):
    return self.action(obs, self.tw.v_cmd)


def load(path, e):
  ck = torch.load(path, map_location=e.device, weights_only=True)
  return from_checkpoint(ck, e)


def from_checkpoint(ck, e):
  if ck.get('format') != FORMAT or ck.get('arch') != 'ame':
    raise ValueError(f"Expected AME-2 checkpoint (format={FORMAT!r}, arch='ame'), got {ck.get('format')!r}/{ck.get('arch')!r}")
  from wheelleg.ame import AMEPolicy
  net = AMEPolicy().to(e.device)
  net.load_state_dict(ck['actor'])
  return Runtime(e, net.eval())
