"""AME-2-inspired Attention Map Encoding, Multi-Headed Critic, and Neural Mapper.

Clean reimplementation for mjlab wheel-leg traversal (arXiv:2601.08485 concepts):
  1. AME2MapEncoder: Local-Global conv stem + 2D spatial coords + Multi-Head
     Proprioception-Query Cross-Attention over the 9x25 elevation grid.
  2. AMEPolicy: Drop-in replacement for CNNPolicy with AME2MapEncoder,
     preserving the exact 925-dim observation contract and ONNX exportability.
  3. MultiHeadCritic: Multi-headed recurrent value network decomposing
     velocity, obstacle/task progress, roll/pose leveling, and smoothness.
  4. NeuralElevationMapper: Lightweight ConvGRU + residual encoder-decoder
     predicting dense elevation (hi, lo) + calibrated uncertainty (log_var)
     from sparse noisy Mid-360 + ToF maps, trained via Gaussian NLL against
     exact terrain ground truth.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class AME2MapEncoder(nn.Module):
  """Local-Global spatial tokens + Proprioception-Query Cross-Attention.

  Uses spatial tokens and standard tensor operations for ONNX export.
  """

  def __init__(
    self,
    in_ch: int = 3,
    prop_dim: int = 256,
    d_model: int = 64,
    num_queries: int = 4,
    num_heads: int = 4,
    grid_h: int = 9,
    grid_w: int = 25,
  ):
    super().__init__()
    assert d_model % num_heads == 0
    self.d_model = d_model
    self.num_queries = num_queries
    self.num_heads = num_heads
    self.head_dim = d_model // num_heads
    self.grid_h = grid_h
    self.grid_w = grid_w

    # Fixed normalized 2D spatial coordinates in [-1, 1] for (y, x)
    ys = torch.linspace(-1.0, 1.0, grid_h)
    xs = torch.linspace(-1.0, 1.0, grid_w)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    self.register_buffer('coords', torch.stack((gx, gy), dim=0).unsqueeze(0), persistent=False)

    # Local spatial feature extractor
    self.local_stem = nn.Sequential(
      nn.Conv2d(in_ch + 2, 48, kernel_size=3, padding=1),
      nn.GroupNorm(8, 48),
      nn.ELU(),
      nn.Conv2d(48, d_model, kernel_size=3, padding=1),
      nn.GroupNorm(8, d_model),
      nn.ELU(),
    )
    # Global context branch fused back into every spatial token
    self.global_proj = nn.Sequential(
      nn.Linear(d_model * 2, d_model),
      nn.LayerNorm(d_model),
      nn.ELU(),
    )
    self.token_fuse = nn.Sequential(
      nn.Conv2d(d_model * 2, d_model, kernel_size=1),
      nn.GroupNorm(8, d_model),
      nn.ELU(),
    )

    # Multi-head proprioception-conditioned cross-attention
    self.q_proj = nn.Linear(prop_dim, num_queries * d_model)
    self.k_proj = nn.Linear(d_model, d_model)
    self.v_proj = nn.Linear(d_model, d_model)
    self.out_proj = nn.Sequential(
      nn.Linear(num_queries * d_model, num_queries * d_model),
      nn.LayerNorm(num_queries * d_model),
      nn.ELU(),
    )

  @property
  def out_dim(self) -> int:
    return self.num_queries * self.d_model

  def encode_tokens(self, m: torch.Tensor) -> torch.Tensor:
    # m: [N, in_ch, 9, 25] -> [N, H*W, D]
    n = m.shape[0]
    coords = self.coords.expand(n, -1, -1, -1)
    loc = self.local_stem(torch.cat((m, coords), dim=1))  # [N, D, H, W]
    g_avg = loc.mean(dim=(2, 3))
    g_max = loc.amax(dim=(2, 3))
    glob = self.global_proj(torch.cat((g_avg, g_max), dim=1))  # [N, D]
    glob_map = glob[:, :, None, None].expand(-1, -1, self.grid_h, self.grid_w)
    tok_map = self.token_fuse(torch.cat((loc, glob_map), dim=1))  # [N, D, H, W]
    return tok_map.flatten(2).transpose(1, 2)  # [N, H*W, D]

  def attend(self, tokens: torch.Tensor, prop_lat: torch.Tensor, return_attn: bool = False):
    n = tokens.shape[0]
    q = self.q_proj(prop_lat).reshape(n, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(tokens).reshape(n, -1, self.num_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(tokens).reshape(n, -1, self.num_heads, self.head_dim).transpose(1, 2)

    scale = 1.0 / math.sqrt(self.head_dim)
    attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)  # [N, H, Q, HW]
    ctx = torch.matmul(attn, v).transpose(1, 2).reshape(n, self.num_queries * self.d_model)
    out = self.out_proj(ctx)
    if return_attn:
      return out, attn
    return out

  def forward(self, m: torch.Tensor, prop_lat: torch.Tensor, return_attn: bool = False):
    return self.attend(self.encode_tokens(m), prop_lat, return_attn=return_attn)


class AMEPolicy(nn.Module):
  """AME-2-inspired Command-Conditioned recurrent perceptive wheel-leg policy.

  Separate physical memory from the current command to reduce sensitivity to
  the training command schedule:
    1. Command-Blind GRU: strips the 6-frame twist command history (prop[:, 132:150])
       and current command (extra[:, 30:36]) from the recurrent backbone so GRU
       hidden state h tracks ONLY physical dynamics and terrain memory.
    2. Current-Frame Command Conditioning (FiLM + Attention Query): encodes the
       instantaneous 6-D command c_t = extra[:, 30:36] to (a) steer Cross-Attention
       queries over the 9x25 terrain tokens and (b) FiLM-modulate (gamma, beta)
       the residual policy head, making action_t strictly Markovian in c_t.
  """
  num_layers = 2
  hidden = 384

  def __init__(self, map_in_ch: int = 3, d_model: int = 64, num_queries: int = 4, num_heads: int = 4):
    super().__init__()
    self.map_in_ch = map_in_ch
    # Optional embedded NeuralElevationMapper (active when has_neural_mapper == 1.0)
    self.register_buffer('has_neural_mapper', torch.tensor(0.0))
    self.neural_mapper = NeuralElevationMapper(hid_ch=32)
    # Pure physical proprioception: prop[:, :132] + right_obs extra[:, :30] = 162 dims (command-blind)
    self.prop_enc = nn.Sequential(nn.LayerNorm(132 + 30), nn.Linear(132 + 30, 256), nn.ELU())
    self.map_enc = AME2MapEncoder(
      in_ch=map_in_ch, prop_dim=256, d_model=d_model, num_queries=num_queries, num_heads=num_heads,
    )
    self.tof_enc = nn.Sequential(nn.Linear(64, 128), nn.LayerNorm(128), nn.ELU(), nn.Linear(128, 128), nn.ELU())
    self.encode_in = nn.Sequential(
      nn.Linear(self.map_enc.out_dim + 128 + 256, 512),
      nn.LayerNorm(512),
      nn.ELU(),
      nn.Linear(512, 384),
      nn.LayerNorm(384),
      nn.ELU(),
    )
    # 100% Command-Blind 2-layer GRU
    self.mem = nn.GRU(384, self.hidden, num_layers=self.num_layers, batch_first=True)

    # Current-frame 6-D command encoder -> Attention Query modulation + FiLM (gamma, beta)
    self.cmd_enc = nn.Sequential(
      nn.Linear(6, 128), nn.LayerNorm(128), nn.ELU(),
      nn.Linear(128, 128), nn.LayerNorm(128), nn.ELU(),
    )
    self.cmd_to_query = nn.Linear(128, 256)
    self.head_in = nn.Sequential(
      nn.Linear(384 + self.hidden + self.map_enc.out_dim + 256 + 128, 512),
      nn.LayerNorm(512),
      nn.ELU(),
    )
    self.head_res1 = nn.Sequential(nn.Linear(512, 512), nn.ELU(), nn.Linear(512, 512), nn.LayerNorm(512))
    self.film1 = nn.Linear(128, 1024)
    self.head_res2 = nn.Sequential(nn.Linear(512, 512), nn.ELU(), nn.Linear(512, 512), nn.LayerNorm(512))
    self.film2 = nn.Linear(128, 1024)
    # Zero-init FiLM layers so modulation starts near identity (1 + 0, + 0)
    nn.init.zeros_(self.film1.weight); nn.init.zeros_(self.film1.bias)
    nn.init.zeros_(self.film2.weight); nn.init.zeros_(self.film2.bias)
    self.head_out = nn.Sequential(nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 7))

    # Decoupled reverse-driving head (active only when request < 0 and has_rev_head == 1).
    # Completely prevents forward obstacle-climb reflexes from hijacking reverse commands
    # while leaving forward traversal, self-righting, and camber leveling bit-for-bit intact.
    self.register_buffer('has_rev_head', torch.tensor(0.0))
    self.rev_map_proj = nn.Sequential(
      nn.Linear(self.map_enc.out_dim + 128, 64), nn.LayerNorm(64), nn.ELU(),
    )
    self.rev_head = nn.Sequential(
      nn.Linear(256 + 128 + 64, 256), nn.LayerNorm(256), nn.ELU(),
      nn.Linear(256, 256), nn.LayerNorm(256), nn.ELU(),
      nn.Linear(256, 6),
    )
    nn.init.zeros_(self.rev_head[-1].weight); nn.init.zeros_(self.rev_head[-1].bias)

    # Embedded in-place fast self-righting branch operating directly on 30-D right_obs
    # (extra_phys = raw[:, 889:919]). Active only when fallen / recovering (has_right_head == 1);
    # leaves all upright driving, obstacles, camber, and reverse bit-for-bit intact.
    self.register_buffer('has_right_head', torch.tensor(0.0))
    self.register_buffer('right_obs_mean', torch.zeros(1, 30))
    self.register_buffer('right_obs_std', torch.ones(1, 30))
    self.right_head = nn.Sequential(
      nn.Linear(30, 256), nn.ELU(),
      nn.Linear(256, 192), nn.ELU(),
      nn.Linear(192, 128), nn.ELU(),
      nn.Linear(128, 6),
    )
    nn.init.zeros_(self.right_head[-1].weight); nn.init.zeros_(self.right_head[-1].bias)

  def pack_obs(self, prop: torch.Tensor, pmap: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
    p = prop.clone().clamp(-8.0, 8.0)
    hist = p[:, -18:].reshape(-1, 6, 3)
    hist[:, :, 0] = extra[:, -6, None] * 3.6
    return torch.cat((p, pmap.nan_to_num().clamp(-10.0, 10.0), extra.nan_to_num().clamp(-10.0, 10.0)), 1)

  def complete_map(self, m: torch.Tensor, tof: torch.Tensor) -> torch.Tensor:
    """The exact grid consumed by both attention queries, also used for diagnostics."""
    # Optional embedded NeuralElevationMapper (inpaint occluded cells + calibrated confidence)
    nm_pred, _ = self.neural_mapper(m, tof, None)
    k_obs = (m[:, 2:3] > 0.5).float()
    nm_hi = k_obs * m[:, 0:1] + (1.0 - k_obs) * nm_pred[:, 0:1].clamp(-0.5, 0.5)
    nm_lo = k_obs * m[:, 1:2] + (1.0 - k_obs) * nm_pred[:, 1:2].clamp(-0.5, 0.5)
    nm_sig = torch.exp(0.5 * nm_pred[:, 2:3])
    nm_conf = torch.maximum(k_obs, torch.exp(-(nm_sig / 0.10).square()).clamp(0.0, 0.95))
    m_nm = torch.cat((nm_hi, nm_lo, nm_conf), dim=1)
    return (1.0 - self.has_neural_mapper) * m + self.has_neural_mapper * m_nm

  def forward(self, raw: torch.Tensor, h: torch.Tensor, return_latents: bool = False):
    # raw: [B, T, 150 + 739 + 36]
    b, t, _ = raw.shape
    flat = raw.reshape(b * t, -1)
    prop_phys = flat[:, :132]          # strip 6-frame twist command history [132:150]
    pmap = flat[:, 150:889]
    extra_phys = flat[:, 889:919]      # 30-D right_obs (pure physical state)
    cmd_t = flat[:, 919:925]           # 6-D instantaneous command [v, sin, cos, spin, wz, mode]

    m = pmap[:, :675].reshape(-1, 3, 9, 25)
    tof = pmap[:, 675:]

    m = self.complete_map(m, tof)

    # 1. Command-blind perception + recurrent state memory
    plat = self.prop_enc(torch.cat((prop_phys, extra_phys), 1))
    tokens = self.map_enc.encode_tokens(m)
    mlat_mem = self.map_enc.attend(tokens, plat)
    tlat = self.tof_enc(tof)
    z = self.encode_in(torch.cat((mlat_mem, tlat, plat), 1)).reshape(b, t, -1)
    memory, h = self.mem(z, h)

    # 2. Current-frame command conditioning (Attention Query + FiLM policy head)
    clat = self.cmd_enc(cmd_t)
    mlat_cmd = self.map_enc.attend(tokens, plat + self.cmd_to_query(clat))
    clat_bt = clat.reshape(b, t, -1)
    feat = torch.cat((z, memory, mlat_cmd.reshape(b, t, -1), plat.reshape(b, t, -1), clat_bt), -1)

    u = self.head_in(feat)
    g1, b1 = self.film1(clat_bt).chunk(2, dim=-1)
    u = F.elu(u + (1.0 + g1) * self.head_res1(u) + b1)
    g2, b2 = self.film2(clat_bt).chunk(2, dim=-1)
    u = F.elu(u + (1.0 + g2) * self.head_res2(u) + b2)

    out = self.head_out(u)
    act = out[..., :6]
    factor = torch.sigmoid(out[..., 6]) * 1.02
    request = raw[..., -6] * 3.6
    speed = torch.where(request > 0, request * factor.clamp(max=1.0), request)

    # Blend in decoupled reverse head when v_cmd < 0 (zero effect when request >= 0)
    rev_gate = self.has_rev_head * (-request / 0.25).clamp(0.0, 1.0).unsqueeze(-1)
    rev_map = self.rev_map_proj(torch.cat((mlat_cmd, tlat), 1)).reshape(b, t, -1)
    rev_in = torch.cat((plat.reshape(b, t, -1), clat_bt, rev_map), -1)
    rev_act = self.rev_head(rev_in)
    act = (1.0 - rev_gate) * act + rev_gate * rev_act

    # Blend in embedded in-place self-righting branch ONLY when genuinely falling/fallen
    # (up < 0.76 -> >40 deg tilt, or body grounded while collapsed/tilted >31 deg) so normal
    # hard-braking / turning wobbles (15-35 deg) stay on the main locomotion policy without
    # premature scissor-leg splitting.
    up_bt = (-raw[..., 891]).clamp(-1.0, 1.0)
    body_bt = raw[..., 911].clamp(0.0, 1.0)
    h_bt = raw[..., 912]
    zero_cmd = ((0.08 - request.abs()) / 0.08).clamp(0.0, 1.0)
    not_upright = ((0.76 - up_bt) / 0.14).clamp(0.0, 1.0)
    body_need = body_bt * torch.maximum(
      ((0.14 - h_bt) / 0.04).clamp(0.0, 1.0),
      ((0.86 - up_bt) / 0.10).clamp(0.0, 1.0),
    )
    need_right = torch.maximum(not_upright, body_need)
    gate_recover = need_right * zero_cmd
    gate_fallen = ((0.50 - up_bt) / 0.12).clamp(0.0, 1.0)
    right_gate = (self.has_right_head * torch.maximum(gate_recover, gate_fallen)).unsqueeze(-1)
    right_in = (extra_phys - self.right_obs_mean) / self.right_obs_std
    right_act = self.right_head(right_in).reshape(b, t, 6).clamp(-1.5, 1.5)
    act = (1.0 - right_gate) * act + right_gate * right_act
    if return_latents:
      return act, speed, h, mlat_mem.reshape(b, t, -1), mlat_cmd.reshape(b, t, -1)
    return act, speed, h


class MultiHeadCritic(nn.Module):
  """AME-2 Multi-Headed Recurrent Critic.

  Outputs K separate value heads (default 4: vel, task, roll_pose, smooth) so
  each reward group computes its own GAE advantage before weighted combination.
  """
  HEAD_NAMES = ('vel', 'task', 'roll', 'smooth')

  def __init__(self, num_heads_out: int = 4, hidden: int = 256):
    super().__init__()
    self.num_heads_out = num_heads_out
    self.hidden = hidden
    self.prop_enc = nn.Sequential(nn.LayerNorm(150 + 36), nn.Linear(150 + 36, 192), nn.ELU())
    self.map_enc = AME2MapEncoder(in_ch=3, prop_dim=192, d_model=48, num_queries=3, num_heads=4)
    self.tof_enc = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ELU())
    self.enc = nn.Sequential(
      nn.Linear(self.map_enc.out_dim + 64 + 192, 256),
      nn.LayerNorm(256),
      nn.ELU(),
    )
    self.mem = nn.GRU(256, hidden, batch_first=True)
    self.heads = nn.ModuleList([
      nn.Sequential(nn.Linear(256 + hidden, 128), nn.ELU(), nn.Linear(128, 1))
      for _ in range(num_heads_out)
    ])

  def forward(self, raw: torch.Tensor, h: torch.Tensor | None = None):
    # raw: [B, T, 925] -> returns [B, T, K] if h is None else ([B, T, K], h_out)
    b, t, _ = raw.shape
    flat = raw.reshape(b * t, -1)
    prop, pmap, extra = flat[:, :150], flat[:, 150:889], flat[:, 889:]
    m = pmap[:, :675].reshape(-1, 3, 9, 25)
    tof = pmap[:, 675:]
    plat = self.prop_enc(torch.cat((prop, extra), 1))
    mlat = self.map_enc(m, plat)
    tlat = self.tof_enc(tof)
    z = self.enc(torch.cat((mlat, tlat, plat), 1)).reshape(b, t, -1)
    mem, h_out = self.mem(z, h)
    feat = torch.cat((z, mem), -1)
    vals = torch.cat([head(feat) for head in self.heads], dim=-1)
    return (vals, h_out) if h is not None else vals


class PrivilegedMultiHeadCritic(nn.Module):
  """Asymmetric Actor-Critic value network for single-stage end-to-end training.

  Consumes the actor's 925-D observation PLUS 237-D privileged ground truth:
    - exact noiseless 9x25 terrain height grid (225-D) concatenated with the
      perceived 3-channel map -> 4-channel AME-2 map encoder;
    - exact physical ground truth (12-D): lin_vel_b(3), projected_gravity_b(3),
      wheel_contacts(2), clearance_h(1), body_contact(1), vx_tgt(1), wz_tgt(1).
  Used ONLY during training; deployed actor (AMEPolicy) remains 100% onboard.
  """
  HEAD_NAMES = ('vel', 'task', 'roll', 'smooth')
  PRIV_DIM = 225 + 12

  def __init__(self, num_heads_out: int = 4, hidden: int = 256):
    super().__init__()
    self.num_heads_out = num_heads_out
    self.hidden = hidden
    self.uses_priv = True
    self.prop_enc = nn.Sequential(nn.LayerNorm(150 + 36 + 12), nn.Linear(150 + 36 + 12, 224), nn.ELU())
    self.map_enc = AME2MapEncoder(in_ch=4, prop_dim=224, d_model=48, num_queries=3, num_heads=4)
    self.tof_enc = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ELU())
    self.enc = nn.Sequential(
      nn.Linear(self.map_enc.out_dim + 64 + 224, 256),
      nn.LayerNorm(256),
      nn.ELU(),
    )
    self.mem = nn.GRU(256, hidden, batch_first=True)
    self.heads = nn.ModuleList([
      nn.Sequential(nn.Linear(256 + hidden, 128), nn.ELU(), nn.Linear(128, 1))
      for _ in range(num_heads_out)
    ])

  def forward(self, raw: torch.Tensor, h: torch.Tensor | None = None, priv: torch.Tensor | None = None):
    # raw: [B, T, 925], priv: [B, T, 237]
    b, t, _ = raw.shape
    flat = raw.reshape(b * t, -1)
    prop, pmap, extra = flat[:, :150], flat[:, 150:889], flat[:, 889:]
    m = pmap[:, :675].reshape(-1, 3, 9, 25)
    tof = pmap[:, 675:]
    if priv is None:
      gt_map = torch.zeros(b * t, 1, 9, 25, device=raw.device, dtype=raw.dtype)
      priv_vec = torch.zeros(b * t, 12, device=raw.device, dtype=raw.dtype)
    else:
      pf = priv.reshape(b * t, -1)
      gt_map = pf[:, :225].reshape(-1, 1, 9, 25)
      priv_vec = pf[:, 225:237]
    plat = self.prop_enc(torch.cat((prop, extra, priv_vec), 1))
    mlat = self.map_enc(torch.cat((m, gt_map), 1), plat)
    tlat = self.tof_enc(tof)
    z = self.enc(torch.cat((mlat, tlat, plat), 1)).reshape(b, t, -1)
    mem, h_out = self.mem(z, h)
    feat = torch.cat((z, mem), -1)
    vals = torch.cat([head(feat) for head in self.heads], dim=-1)
    return (vals, h_out) if h is not None else vals


def multi_head_gae(
  rewards: torch.Tensor,
  values: torch.Tensor,
  dones: torch.Tensor,
  weights: torch.Tensor | tuple[float, ...] = (1.0, 1.0, 1.0, 0.5),
  gamma: float = 0.99,
  lam: float = 0.95,
):
  """Compute per-head GAE returns and weighted normalized combined advantage.

  Args:
    rewards: [T, N, K] per-group rewards
    values:  [T, N, K] per-head value predictions
    dones:   [T, N] bool/float episode terminal mask
    weights: [K] combination weights for policy gradient advantage
  Returns:
    adv_combined: [T, N] weighted sum of normalized per-head advantages
    returns:      [T, N, K] per-head value targets
  """
  t_len, n_envs, k = rewards.shape
  adv = torch.zeros_like(rewards)
  last = torch.zeros(n_envs, k, device=rewards.device, dtype=rewards.dtype)
  not_done = (1.0 - dones.float()).unsqueeze(-1)
  for t in range(t_len - 1, -1, -1):
    next_v = values[t + 1] if t + 1 < t_len else torch.zeros_like(values[t])
    delta = rewards[t] + gamma * next_v * not_done[t] - values[t]
    last = delta + gamma * lam * not_done[t] * last
    adv[t] = last
  returns = adv + values

  # Normalize each head independently so high-variance heads never drown out roll/smoothness
  w = torch.as_tensor(weights, device=rewards.device, dtype=rewards.dtype).view(1, 1, k)
  mean = adv.mean(dim=(0, 1), keepdim=True)
  std = adv.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
  adv_norm = (adv - mean) / std
  adv_combined = (adv_norm * w).sum(dim=-1)
  return adv_combined, returns


class NeuralElevationMapper(nn.Module):
  """Mid-360 + ToF mapper. The actor resets its spatial state on every call.

  Takes a sparse, noisy [B, 3, 9, 25] elevation map (h_hi, h_lo, known) plus
  8x8 front ToF distances [B, 64] and recurrent spatial memory [B, C, 9, 25],
  and predicts dense [h_hi, h_lo] + calibrated uncertainty log_var [B, 3, 9, 25].
  """

  def __init__(self, hid_ch: int = 32):
    super().__init__()
    self.hid_ch = hid_ch
    self.tof_proj = nn.Sequential(nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 8 * 9))
    # Spatial encoder: 3 map channels + 8 ToF-column channels -> hid_ch
    self.enc = nn.Sequential(
      nn.Conv2d(3 + 8, hid_ch, kernel_size=3, padding=1),
      nn.GroupNorm(4, hid_ch),
      nn.ELU(),
    )
    # Lightweight ConvGRU gates
    self.gates = nn.Conv2d(hid_ch * 2, hid_ch * 2, kernel_size=3, padding=1)
    self.cand = nn.Conv2d(hid_ch * 2, hid_ch, kernel_size=3, padding=1)
    # Residual inpainting decoder -> [h_hi, h_lo, log_var]
    self.dec = nn.Sequential(
      nn.Conv2d(hid_ch, hid_ch, kernel_size=3, padding=1),
      nn.GroupNorm(4, hid_ch),
      nn.ELU(),
      nn.Conv2d(hid_ch, 3, kernel_size=1),
    )

  def init_state(self, batch_size: int, device, dtype=torch.float32) -> torch.Tensor:
    return torch.zeros(batch_size, self.hid_ch, 9, 25, device=device, dtype=dtype)

  def forward(self, raw_map: torch.Tensor, tof: torch.Tensor, h_map: torch.Tensor | None = None):
    # raw_map: [B, 3, 9, 25], tof: [B, 64], h_map: [B, hid_ch, 9, 25]
    b = raw_map.shape[0]
    if h_map is None:
      h_map = self.init_state(b, raw_map.device, raw_map.dtype)
    # Broadcast front ToF context across the 25 X columns (strongest cue near robot nose)
    tof_feat = self.tof_proj(tof).reshape(b, 8, 9, 1).expand(-1, -1, -1, 25)
    x = self.enc(torch.cat((raw_map, tof_feat), dim=1))
    zr = torch.sigmoid(self.gates(torch.cat((x, h_map), dim=1)))
    z_gate, r_gate = zr.chunk(2, dim=1)
    h_tilde = torch.tanh(self.cand(torch.cat((x, r_gate * h_map), dim=1)))
    h_next = (1.0 - z_gate) * h_map + z_gate * h_tilde

    out = self.dec(h_next)
    # Residual on observed cells + bounded log_var in [-6, 1]
    known = (raw_map[:, 2:3] > 0.5).float()
    h_hi = known * raw_map[:, 0:1] + (1.0 - known) * out[:, 0:1] + 0.15 * known * out[:, 0:1]
    h_lo = known * raw_map[:, 1:2] + (1.0 - known) * out[:, 1:2] + 0.15 * known * out[:, 1:2]
    log_var = out[:, 2:3].clamp(-6.0, 1.0)
    return torch.cat((h_hi, h_lo, log_var), dim=1), h_next

  @staticmethod
  def gaussian_nll_loss(pred: torch.Tensor, gt_h: torch.Tensor) -> torch.Tensor:
    """Supervised Gaussian NLL loss against exact ground-truth elevation map.

    Args:
      pred: [B, 3, 9, 25] -> (h_hi, h_lo, log_var)
      gt_h: [B, 9, 25] exact ground-truth surface height relative to ground
    """
    h_hi = pred[:, 0]
    h_lo = pred[:, 1]
    log_var = pred[:, 2]
    inv_var = torch.exp(-log_var)
    err_hi = (h_hi - gt_h).square()
    nll = 0.5 * (err_hi * inv_var + log_var)
    # Also supervise h_lo softly with L1/Huber
    lo_loss = F.smooth_l1_loss(h_lo, gt_h, beta=0.05)
    return nll.mean() + 0.35 * lo_loss
