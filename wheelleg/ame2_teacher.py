"""Official AME-2 Stage 1 Privileged Ground-Truth-Map Teacher & MoE Critic.

Implements the official AME-2 architecture (Zhang et al., IEEE T-RO 2026,
arXiv:2601.08485) adapted for the RMUC2027 continuous-hip wheel-leg robot:

  1. AME2TeacherPolicy:
     - Consumes ONLY noiseless privileged proprioception (including exact
       base_lin_vel, NOT accessible to the student), instantaneous 6-D driving
       command, and the exact simulation ground-truth 2-layer 9x25 elevation
       map (gt_hi, gt_lo, 1.0).
     - Uses ZERO real sensors (no Mid-360 raytracing, no ToF, no latency,
       no hand-crafted jump skill phase machine).
     - Shares the exact AME2MapEncoder geometry and 256-D latent dimensions
       (mlat_mem, mlat_cmd) with the deployable AMEPolicy student, enabling
       direct official AME-2 representation alignment MSE loss in Stage 2.
     - Excludes contact forces from the teacher actor (official AME-2 Sec IV-B)
       so the teacher-student observability gap stays tight.

  2. AME2MoECritic:
     - Asymmetric 16-expert Mixture-of-Experts value network (official AME-2
       Sec IV-B) with 4 multi-head GAE outputs (vel, task, balance, smooth).
     - Shared critic architecture usable in both Stage 1 (Teacher RL) and
       Stage 2 (Student PPO + Distillation), consuming critic-only privileged
       contact & terrain signals.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from mjlab.utils.lab_api.math import quat_apply_inverse

from wheelleg import env as T, righting as R, wall_course as WC
from wheelleg.ame import AME2MapEncoder
from wheelleg.righting import wrap

AME2_TEACHER_FORMAT = 'ame2-teacher-1'
TEACHER_PROP_DIM = 34
TEACHER_CMD_DIM = 6
TEACHER_MAP_SHAPE = (3, 9, 25)
TEACHER_MAP_DIM = 3 * 9 * 25
CRITIC_PRIV_DIM = 9
MAP_CLIP = 0.5
ACT_DIM = 6
HEAD_NAMES = ('vel', 'task', 'balance', 'smooth')
NUM_HEADS = len(HEAD_NAMES)


def attach_up_scan(cfg) -> None:
  """Attach the upward overhang scan site/sensor to a robot env config if absent."""
  from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg

  if any(s.name == 'up_scan' for s in cfg.scene.sensors):
    return
  robot_cfg = cfg.scene.entities['robot']
  orig_spec_fn = robot_cfg.spec_fn

  def _spec_with_up():
    spec = orig_spec_fn()
    body = spec.body('base_link')
    if not any(s.name == 'up_scan' for s in body.sites):
      body.add_site(name='up_scan', pos=(T.SCAN_SITE[0], T.SCAN_SITE[1], -0.24))
    return spec

  robot_cfg.spec_fn = _spec_with_up
  up_scan = RayCastSensorCfg(
    name='up_scan',
    frame=ObjRef(type='site', name='up_scan', entity='robot'),
    pattern=GridPatternCfg(size=T.SCAN_SIZE, resolution=T.SCAN_RES, direction=(0.0, 0.0, 1.0)),
    ray_alignment='yaw',
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  cfg.scene.sensors = (*cfg.scene.sensors, up_scan)


def is_ame2_teacher_checkpoint(ckpt) -> bool:
  """Return True if ``ckpt`` (path or dict) is an AME-2 privileged teacher."""
  if isinstance(ckpt, (str, Path)):
    data = torch.load(ckpt, map_location='cpu', weights_only=False)
  else:
    data = ckpt
  return isinstance(data, Mapping) and data.get('format') == AME2_TEACHER_FORMAT


def extract_gt_map(
  env,
  *,
  scan_hi: str = 'fwd_scan',
  scan_up: str = 'up_scan',
  clip: float = MAP_CLIP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Compute exact 2-layer ground-truth elevation map [N, 3, 9, 25].

  Uses downward ``fwd_scan`` for top surface ``gt_hi`` and upward ``up_scan``
  (when attached) to detect overhangs / elevated narrow beams where open air
  exists below ``gt_hi``, yielding exact ``gt_lo`` with zero terrain IDs.

  Returns:
    gt_map:    [N, 3, 9, 25] -> (rel_hi, rel_lo, 1.0) clipped to [-clip, clip]
    ground_z:  [N] world Z of terrain directly beneath robot wheels
    roughness: [N] local elevation span (max - min) in corridor around/ahead
  """
  n = env.num_envs
  dev = env.device
  hi_data = env.scene[scan_hi].data
  hi_dist = hi_data.distances.view(n, 9, 25)
  hi_z = hi_data.hit_pos_w[..., 2].view(n, 9, 25)
  # Fallback for missing sky/void rays (e.g., far drop)
  base_z = env.scene['robot'].data.root_link_pos_w[:, 2]
  hi_z = torch.where(hi_dist >= 0, hi_z, base_z[:, None, None] - 1.0)

  # Reference ground Z directly under the chassis band (rows 2..6, cols 4..8 -> x in [-0.2, +0.2])
  under_patch = hi_z[:, 2:7, 4:9]
  ground_z = under_patch.amax(dim=1).mean(dim=1)

  if scan_up in env.scene.sensors:
    up_data = env.scene[scan_up].data
    up_dist = up_data.distances.view(n, 9, 25)
    up_z = up_data.hit_pos_w[..., 2].view(n, 9, 25)
    overhang = (up_dist > 0.02) & (up_z < hi_z - 0.03)
    lo_z = torch.where(overhang, torch.minimum(hi_z, ground_z[:, None, None]), hi_z)
  else:
    lo_z = hi_z

  rel_hi = (hi_z - ground_z[:, None, None]).clamp(-clip, clip)
  rel_lo = (lo_z - ground_z[:, None, None]).clamp(-clip, clip)
  known = torch.ones_like(rel_hi)
  gt_map = torch.stack((rel_hi, rel_lo, known), dim=1)

  # Longitudinal roughness along X (steps/walls/beams/stairs/ripples/ramps),
  # intentionally invariant to smooth lateral camber side-slopes!
  corridor_hi = rel_hi[:, 2:7, 3:19]
  corridor_lo = rel_lo[:, 2:7, 3:19]
  long_span = (corridor_hi.amax(dim=2) - corridor_hi.amin(dim=2)).amax(dim=1)
  overhang_span = (corridor_hi - corridor_lo).amax(dim=(1, 2))
  roughness = torch.maximum(long_span, overhang_span)
  return gt_map, ground_z, roughness


def extract_teacher_proprio(
  env,
  ground_z: torch.Tensor,
  prev_action: torch.Tensor,
) -> torch.Tensor:
  """Assemble noiseless 34-D privileged proprioception (no contact forces)."""
  r = env.scene['robot'].data
  hips, wheels, wheel_geoms = R.refs(env)
  # Periodic leg angles relative to default stance (matches continuous-hip contract)
  q_leg = wrap(r.joint_pos[:, hips] - r.default_joint_pos[:, hips])
  qd_leg = (r.joint_vel[:, hips] * 0.1).clamp(-4.0, 4.0)
  qd_whl = (r.joint_vel[:, wheels] * 0.05).clamp(-4.0, 4.0)
  last_act = env.action_manager.action.clamp(-1.5, 1.5)
  prev_act = prev_action.clamp(-1.5, 1.5)

  # Left and right wheel vertical offsets in base frame
  base_pos = r.root_link_pos_w[:, None, :]
  w_rel_w = r.geom_pos_w[:, wheel_geoms] - base_pos
  q_rep = r.root_link_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
  w_rel_b = quat_apply_inverse(q_rep, w_rel_w.reshape(-1, 3)).reshape(-1, 2, 3)
  wheel_rel_z = w_rel_b[:, :, 2].clamp(-0.6, 0.2)
  base_h = (r.root_link_pos_w[:, 2] - ground_z).clamp(-0.3, 1.5).unsqueeze(-1)

  return torch.cat((
    (r.root_link_lin_vel_b / 4.0).clamp(-3.0, 3.0),
    (r.root_link_ang_vel_b * 0.25).clamp(-4.0, 4.0),
    r.projected_gravity_b.clamp(-1.0, 1.0),
    q_leg.clamp(-4.0, 4.0),
    qd_leg,
    qd_whl,
    last_act,
    prev_act,
    wheel_rel_z,
    base_h,
  ), dim=1)


def extract_cmd_6d(env, request: torch.Tensor | None = None) -> torch.Tensor:
  """Assemble the shared 6-D driving command [v/3.6, sin, cos, spin, wz/5, mode]."""
  tw = env.command_manager.get_term('twist')
  r = env.scene['robot'].data
  if hasattr(tw, 'phi_g'):
    # ModeCommand (RMUC Arena / RandomElements / CamberLanes)
    req = tw.v_cmd if request is None else request
    err = tw.phi_g - r.heading_w
    return torch.stack((
      req / float(WC.SPEED),
      err.sin(),
      err.cos(),
      tw.spin_btn.float(),
      tw.wz_cmd.clamp(-4.5, 4.5) / 5.0,
      (tw.mode == 2).float(),
    ), dim=1)

  # UnifiedDriveCommand / DriveTwist
  vel_cmd = tw.vel_command_b
  req = vel_cmd[:, 0] if request is None else request
  wz = vel_cmd[:, 2]
  head = r.heading_w
  follow = getattr(tw, 'follow_heading', getattr(tw, 'is_heading_env', torch.zeros_like(req, dtype=torch.bool)))
  target_h = getattr(tw, 'heading_target', torch.zeros_like(head))
  raw_err = target_h - head
  err = torch.where(follow, torch.atan2(raw_err.sin(), raw_err.cos()), torch.zeros_like(head))
  spin = getattr(tw, 'spin_flag', ((~follow) & (wz.abs() > 2.5))).float()
  mode2 = torch.zeros_like(req)
  return torch.stack((
    req / float(WC.SPEED),
    err.sin(),
    err.cos(),
    spin,
    wz.clamp(-5.0, 5.0) / 5.0,
    mode2,
  ), dim=1)


def extract_critic_priv(
  env,
  roughness: torch.Tensor,
  air_time: torch.Tensor,
  progress_frac: torch.Tensor,
  v_cmd: torch.Tensor,
) -> torch.Tensor:
  """Assemble 9-D critic-only privileged signals (never passed to any actor)."""
  r = env.scene['robot'].data
  wc = (env.scene['wheel_contact'].data.found.reshape(env.num_envs, 2) > 0).float()
  bc = (env.scene['body_contact'].data.found.reshape(env.num_envs, -1) > 0).any(dim=1, keepdim=True).float()
  vx_err = ((r.root_link_lin_vel_b[:, 0] - v_cmd) / 4.0).clamp(-2.0, 2.0).unsqueeze(-1)
  wz_cur = (r.root_link_ang_vel_b[:, 2] / 5.0).clamp(-2.0, 2.0).unsqueeze(-1)
  up = (-r.projected_gravity_b[:, 2]).clamp(-1.0, 1.0).unsqueeze(-1)
  return torch.cat((
    wc,
    bc,
    air_time.clamp(0.0, 2.0).unsqueeze(-1),
    roughness.clamp(0.0, 1.0).unsqueeze(-1),
    progress_frac.clamp(0.0, 1.0).unsqueeze(-1),
    vx_err,
    wz_cur,
    up,
  ), dim=1)


class AME2TeacherPolicy(nn.Module):
  """Official AME-2 Stage 1 Privileged Ground-Truth-Map Teacher Actor.

  Feedforward Markov actor using the exact same AME2MapEncoder geometry and
  256-D spatial embeddings (mlat_mem, mlat_cmd) as deployable AMEPolicy.
  """

  def __init__(
    self,
    prop_dim: int = TEACHER_PROP_DIM,
    cmd_dim: int = TEACHER_CMD_DIM,
    init_std: float = 0.70,
  ):
    super().__init__()
    self.prop_dim = prop_dim
    self.cmd_dim = cmd_dim
    self.prop_enc = nn.Sequential(
      nn.LayerNorm(prop_dim),
      nn.Linear(prop_dim, 256),
      nn.ELU(),
      nn.Linear(256, 256),
      nn.LayerNorm(256),
      nn.ELU(),
    )
    self.cmd_enc = nn.Sequential(
      nn.Linear(cmd_dim, 128),
      nn.LayerNorm(128),
      nn.ELU(),
      nn.Linear(128, 128),
      nn.ELU(),
    )
    self.cmd_to_query = nn.Linear(128, 256)
    self.map_enc = AME2MapEncoder(
      in_ch=3, prop_dim=256, d_model=64, num_queries=4, num_heads=4, grid_h=9, grid_w=25,
    )
    in_head = self.map_enc.out_dim * 2 + 256 + 128
    self.head_in = nn.Sequential(nn.Linear(in_head, 512), nn.LayerNorm(512), nn.ELU())
    self.head_res1 = nn.Sequential(nn.Linear(512, 512), nn.ELU(), nn.Linear(512, 512), nn.LayerNorm(512))
    self.film1 = nn.Linear(128, 1024)
    self.head_res2 = nn.Sequential(nn.Linear(512, 512), nn.ELU(), nn.Linear(512, 512), nn.LayerNorm(512))
    self.film2 = nn.Linear(128, 1024)
    nn.init.zeros_(self.film1.weight); nn.init.zeros_(self.film1.bias)
    nn.init.zeros_(self.film2.weight); nn.init.zeros_(self.film2.bias)
    self.head_out = nn.Sequential(nn.Linear(512, 256), nn.ELU(), nn.Linear(256, ACT_DIM))
    # Small policy output init (standard PPO stability: zero-centered neutral stance, low initial KL)
    nn.init.orthogonal_(self.head_out[-1].weight, gain=0.01)
    nn.init.zeros_(self.head_out[-1].bias)
    self.log_std = nn.Parameter(torch.full((ACT_DIM,), math.log(init_std)))

  @property
  def std(self) -> torch.Tensor:
    return self.log_std.clamp(math.log(0.10), math.log(0.95)).exp()

  def forward(
    self,
    prop: torch.Tensor,
    gt_map: torch.Tensor,
    cmd: torch.Tensor,
    return_latents: bool = False,
  ):
    plat = self.prop_enc(prop)
    clat = self.cmd_enc(cmd)
    tokens = self.map_enc.encode_tokens(gt_map)
    mlat_mem = self.map_enc.attend(tokens, plat)
    mlat_cmd = self.map_enc.attend(tokens, plat + self.cmd_to_query(clat))
    u = self.head_in(torch.cat((mlat_mem, mlat_cmd, plat, clat), dim=-1))
    g1, b1 = self.film1(clat).chunk(2, dim=-1)
    u = F.elu(u + (1.0 + g1) * self.head_res1(u) + b1)
    g2, b2 = self.film2(clat).chunk(2, dim=-1)
    u = F.elu(u + (1.0 + g2) * self.head_res2(u) + b2)
    mean = self.head_out(u)
    if return_latents:
      return mean, mlat_mem, mlat_cmd
    return mean

  def act_and_logprob(self, prop: torch.Tensor, gt_map: torch.Tensor, cmd: torch.Tensor):
    mean = self.forward(prop, gt_map, cmd)
    std = self.std.expand_as(mean)
    dist = torch.distributions.Normal(mean, std)
    sample = dist.sample()
    logp = dist.log_prob(sample).sum(dim=-1)
    return sample, logp, mean, std

  def evaluate_actions(self, prop: torch.Tensor, gt_map: torch.Tensor, cmd: torch.Tensor, actions: torch.Tensor):
    mean = self.forward(prop, gt_map, cmd)
    std = self.std.expand_as(mean)
    dist = torch.distributions.Normal(mean, std)
    logp = dist.log_prob(actions).sum(dim=-1)
    entropy = dist.entropy().sum(dim=-1)
    return logp, entropy, mean, std


class AME2MoECritic(nn.Module):
  """Official AME-2 Asymmetric 16-Expert MoE Multi-Head Critic.

  Consumes privileged proprio, command, critic-only contact/progress signals,
  and exact ground-truth 2-layer elevation map. Shared between Stage 1 and
  Stage 2 (never deployed).
  """

  HEAD_NAMES = HEAD_NAMES

  def __init__(
    self,
    prop_dim: int = TEACHER_PROP_DIM,
    cmd_dim: int = TEACHER_CMD_DIM,
    priv_dim: int = CRITIC_PRIV_DIM,
    num_experts: int = 16,
    expert_hidden: int = 192,
    num_heads_out: int = NUM_HEADS,
  ):
    super().__init__()
    self.num_experts = num_experts
    self.num_heads_out = num_heads_out
    self.map_cnn = nn.Sequential(
      nn.Conv2d(3, 24, kernel_size=3, padding=1), nn.ELU(),
      nn.Conv2d(24, 48, kernel_size=3, stride=(1, 2), padding=1), nn.ELU(),
      nn.Conv2d(48, 48, kernel_size=3, stride=(2, 2), padding=1), nn.ELU(),
      nn.Flatten(),
      nn.Linear(48 * 5 * 7, 192),
      nn.LayerNorm(192),
      nn.ELU(),
    )
    in_dim = prop_dim + cmd_dim + priv_dim + 192
    self.trunk = nn.Sequential(
      nn.LayerNorm(in_dim),
      nn.Linear(in_dim, 384),
      nn.LayerNorm(384),
      nn.ELU(),
    )
    self.gate = nn.Linear(384, num_experts)
    # Batched 16-expert two-layer MLP evaluated in parallel via einsum.
    self.w1 = nn.Parameter(torch.empty(num_experts, 384, expert_hidden))
    self.b1 = nn.Parameter(torch.zeros(num_experts, expert_hidden))
    self.w2 = nn.Parameter(torch.empty(num_experts, expert_hidden, num_heads_out))
    self.b2 = nn.Parameter(torch.zeros(num_experts, num_heads_out))
    nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
    nn.init.normal_(self.w2, mean=0.0, std=0.02)

  def forward(
    self,
    prop: torch.Tensor,
    gt_map: torch.Tensor,
    cmd: torch.Tensor,
    priv: torch.Tensor,
  ) -> torch.Tensor:
    mf = self.map_cnn(gt_map)
    z = self.trunk(torch.cat((prop, cmd, priv, mf), dim=-1))  # [N, 384]
    w = torch.softmax(self.gate(z), dim=-1)                   # [N, E]
    h = F.elu(torch.einsum('nd,edh->neh', z, self.w1) + self.b1[None])
    vals_e = torch.einsum('neh,eho->neo', h, self.w2) + self.b2[None]
    return torch.einsum('ne,neo->no', w, vals_e)              # [N, K]


def save_ame2_teacher(
  path: str | Path,
  actor: AME2TeacherPolicy,
  critic: AME2MoECritic | None = None,
  iteration: int = 0,
  metrics: dict | None = None,
) -> None:
  """Save Stage 1 AME-2 privileged teacher checkpoint atomically."""
  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  payload = dict(
    format=AME2_TEACHER_FORMAT,
    contract=WC.CONTRACT,
    prop_dim=actor.prop_dim,
    cmd_dim=actor.cmd_dim,
    actor={k: v.detach().cpu() for k, v in actor.state_dict().items()},
    iteration=int(iteration),
    metrics=metrics or {},
  )
  if critic is not None:
    payload['critic'] = {k: v.detach().cpu() for k, v in critic.state_dict().items()}
  tmp = out.with_suffix('.tmp')
  torch.save(payload, tmp)
  tmp.replace(out)


def load_ame2_teacher(
  path: str | Path,
  device,
  with_critic: bool = False,
) -> AME2TeacherPolicy | tuple[AME2TeacherPolicy, AME2MoECritic]:
  """Load Stage 1 AME-2 privileged teacher (and optionally its MoE critic)."""
  ck = torch.load(path, map_location=device, weights_only=False)
  if not is_ame2_teacher_checkpoint(ck):
    raise ValueError(f'{path}: expected format {AME2_TEACHER_FORMAT!r}')
  actor = AME2TeacherPolicy(
    prop_dim=int(ck.get('prop_dim', TEACHER_PROP_DIM)),
    cmd_dim=int(ck.get('cmd_dim', TEACHER_CMD_DIM)),
  ).to(device)
  actor.load_state_dict(ck['actor'], strict=True)
  if not with_critic:
    return actor.eval().requires_grad_(False)
  critic = AME2MoECritic().to(device)
  if 'critic' in ck:
    critic.load_state_dict(ck['critic'], strict=True)
  return actor, critic


class AME2TeacherRuntime:
  """Evaluation & Stage 2 supervision runtime wrapper for AME2TeacherPolicy.

  Strict isolation invariant: consumes ONLY simulation ground-truth elevation
  maps (fwd_scan + up_scan) and privileged robot proprioception — never reads
  Mid-360/ToF student_map tensors.
  """

  is_ame2_teacher = True
  is_blind = False

  def __init__(self, path: str | Path, env):
    self.e = env
    self.actor = load_ame2_teacher(path, env.device, with_critic=False)
    self.reset()

  def reset(self, env_ids=None) -> None:
    if env_ids is None or not hasattr(self, 'prev_action'):
      self.prev_action = torch.zeros(self.e.num_envs, ACT_DIM, device=self.e.device)
      self.speed = torch.zeros(self.e.num_envs, device=self.e.device)
    else:
      self.prev_action[env_ids] = 0.0
      self.speed[env_ids] = 0.0

  def _inputs(self, request: torch.Tensor | None = None):
    gt_map, ground_z, _ = extract_gt_map(self.e)
    prop = extract_teacher_proprio(self.e, ground_z, self.prev_action)
    cmd = extract_cmd_6d(self.e, request)
    return prop, gt_map, cmd

  @torch.no_grad()
  def act_with_latents(
    self,
    obs=None,
    request: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del obs  # Strictly ignore any onboard perception tensors.
    prop, gt_map, cmd = self._inputs(request)
    mean, mlat_mem, mlat_cmd = self.actor(prop, gt_map, cmd, return_latents=True)
    act = mean.clamp(-1.5, 1.5)
    self.prev_action = self.e.action_manager.action.detach().clamp(-1.5, 1.5).clone()
    self.speed = (cmd[:, 0] * float(WC.SPEED)).detach().clone()
    return act, mlat_mem, mlat_cmd

  @torch.no_grad()
  def action(self, obs=None, request: torch.Tensor | None = None) -> torch.Tensor:
    act, _, _ = self.act_with_latents(obs, request)
    return act

  def step(self, obs, request, *_):
    return self.action(obs, request)

  def __call__(self, obs=None) -> torch.Tensor:
    return self.action(obs, None)
