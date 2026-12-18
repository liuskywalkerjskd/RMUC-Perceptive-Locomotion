"""Perception for the wheel-leg robot: simulated Mid-360 + front ToF -> local elevation map.

Defects modelled here, all absent
from the exact forward scan:
  * real Mid-360 mounting (rolled 45 deg, right side): directions are drawn every step from an
    offline pool of rays that can reach the traversal corridor (mid360_pool.npy), emulating the
    non-repetitive scan at ~half the real point density in that region;
  * chassis self-occlusion (robot collision boxes are in the ray groups; self hits dropped) and
    occlusion shadows behind step edges / inside gaps (cells stay "unknown");
  * range noise, a per-episode height bias, odometry drift (random walk, applied to the stored
    points), a short point memory (buffer_steps) and processing latency (latency_steps);
  * a front 8x8 multi-zone ToF (VL53L5CX-like): nearest return per zone, noise and dropout,
    sampled at ~12.5 Hz, merged into the same point buffer (covers vertical faces near the nose).
The map uses the same yaw-aligned grid as the exact forward scan, so the trigger logic is shared.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import torch

POOL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "mid360_pool.npy")
WHEEL_RADIUS = 0.058


@dataclass
class Mid360PatternCfg:
  """Duck-typed mjlab ray pattern: a random subset of the precomputed Mid-360 direction pool."""
  rays: int = 512

  def generate_rays(self, mj_model, device):
    del mj_model
    pool = torch.from_numpy(np.load(POOL_FILE)).to(device=device, dtype=torch.float32)
    idx = torch.randperm(pool.shape[0], device=device)[: self.rays]
    return torch.zeros(self.rays, 3, device=device), pool[idx].contiguous()


@dataclass
class ToFPatternCfg:
  """8x8 zones x (sub x sub) sub-rays over a square FoV, forward = +x of the site frame."""
  zones: int = 8
  sub: int = 2
  fov_deg: float = 45.0

  def generate_rays(self, mj_model, device):
    del mj_model
    half = math.radians(self.fov_deg) / 2
    c = torch.linspace(-half, half, self.zones)
    step = float(c[1] - c[0])
    so = torch.linspace(-step / 3, step / 3, self.sub)
    dirs = []
    for el in c:                 # rows: elevation (top -> bottom)
      for az in c:               # cols: azimuth
        for sel in so:
          for saz in so:
            a, e = float(az + saz), float(el + sel)
            dirs.append([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), -math.sin(e)])
    d = torch.tensor(dirs, dtype=torch.float32, device=device)
    return torch.zeros_like(d), d


@dataclass
class PerceptionCfg:
  mid360_sensor: str = "mid360"
  tof_sensor: str = "tof"
  buffer_steps: int = 20            # 0.4 s of points at 50 Hz
  latency_steps: int = 3            # newest 60 ms of points not yet in the map
  tof_period_steps: int = 4         # ~12.5 Hz
  noise_z: float = 0.01
  height_bias: float = 0.02         # per-episode, uniform +-
  drift_xy: float = 0.02            # m / sqrt(s)
  drift_z: float = 0.01             # m / sqrt(s)
  ground_kin_noise: float = 0.005   # wheel-kinematics ground estimate noise
  tof_noise_frac: float = 0.03
  tof_noise_floor: float = 0.005
  tof_dropout: float = 0.02
  tof_range: tuple[float, float] = (0.02, 3.5)
  carve_depth: float = 0.05         # returns this far below ground create pit evidence
  # robot body in base frame (points inside are self hits and dropped)
  self_box: tuple[tuple[float, float], ...] = ((-0.36, 0.33), (-0.30, 0.30), (-0.34, 0.32))


class PerceptionModel:
  """Per-env point memory -> delayed yaw-aligned elevation map with known-mask."""

  def __init__(self, env, cfg: PerceptionCfg, robot, scan_x: torch.Tensor, scan_y: torch.Tensor,
               wheel_body_ids):
    self.env, self.cfg, self.robot = env, cfg, robot
    dev = env.device
    n = env.num_envs
    self.n, self.dev = n, dev
    self.mid = env.scene[cfg.mid360_sensor]
    self.tof = env.scene[cfg.tof_sensor]
    self.pool = torch.from_numpy(np.load(POOL_FILE)).to(device=dev, dtype=torch.float32)
    self.n_mid = self.mid.data.distances.shape[1]
    self.n_tof_rays = self.tof.data.distances.shape[1]
    self.n_tof = self.n_tof_rays // 4
    R = self.n_mid + self.n_tof
    K = cfg.buffer_steps
    self.K, self.R = K, R
    self.pts = torch.zeros(n, K, R, 3, device=dev)
    self.valid = torch.zeros(n, K, R, dtype=torch.bool, device=dev)
    # ray-carving evidence for negative obstacles (one per Mid-360 ray)
    self.cpts = torch.zeros(n, K, self.n_mid, 3, device=dev)
    self.cvalid = torch.zeros(n, K, self.n_mid, dtype=torch.bool, device=dev)
    self.slot = 0
    self.step_i = 0
    self.drift = torch.zeros(n, 3, device=dev)
    self.bias = torch.zeros(n, device=dev)
    self.xs = scan_x.to(dev)            # base-relative x of cell centres
    self.ys = scan_y.to(dev)
    self.nx, self.ny = len(scan_x), len(scan_y)
    self.res = float(scan_x[1] - scan_x[0])
    self.map_h = torch.zeros(n, self.ny, self.nx, device=dev)
    self.map_k = torch.zeros(n, self.ny, self.nx, dtype=torch.bool, device=dev)
    self.map_lo = torch.zeros(n, self.ny, self.nx, device=dev)
    self.wheel_ids = wheel_body_ids
    self.ground_est = torch.zeros(n, device=dev)
    b = cfg.self_box
    self.box_lo = torch.tensor([b[0][0], b[1][0], b[2][0]], device=dev)
    self.box_hi = torch.tensor([b[0][1], b[1][1], b[2][1]], device=dev)

  def reset(self, env_ids):
    if env_ids is None or len(env_ids) == 0:
      return
    self.valid[env_ids] = False
    self.cvalid[env_ids] = False
    self.map_k[env_ids] = False
    self.drift[env_ids] = 0.0
    self.bias[env_ids] = (torch.rand(len(env_ids), device=self.dev) * 2 - 1) * self.cfg.height_bias

  def _base_frame(self, p):
    """world points (n, M, 3) -> base frame."""
    pos = self.robot.data.root_link_pos_w[:, None, :]
    q = self.robot.data.root_link_quat_w                # (w, x, y, z)
    w, x, y, z = q.unbind(-1)
    Rm = torch.stack([
      1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)
    return torch.einsum("nji,nmj->nmi", Rm, p - pos)

  @torch.no_grad()
  def update(self, dt: float):
    c, n = self.cfg, self.n
    # --- odometry drift (random walk) ---
    sd = torch.tensor([c.drift_xy, c.drift_xy, c.drift_z], device=self.dev) * math.sqrt(dt)
    self.drift += torch.randn(n, 3, device=self.dev) * sd

    # --- Mid-360 hits ---
    md = self.mid.data
    hp = md.hit_pos_w.clone()
    ok = md.distances > 0
    hp[..., 2] += torch.randn_like(hp[..., 2]) * c.noise_z
    hb = self._base_frame(hp)
    ok &= ~((hb > self.box_lo) & (hb < self.box_hi)).all(-1)

    # --- ToF (every tof_period_steps) ---
    tp = torch.zeros(n, self.n_tof, 3, device=self.dev)
    tok = torch.zeros(n, self.n_tof, dtype=torch.bool, device=self.dev)
    if self.step_i % c.tof_period_steps == 0:
      td = self.tof.data
      dist = td.distances.view(n, self.n_tof, 4)
      dist = torch.where(dist > 0, dist, torch.full_like(dist, 1e3))
      dmin, j = dist.min(-1)
      hit = td.hit_pos_w.view(n, self.n_tof, 4, 3).gather(2, j[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
      org = td.pos_w[:, None, :]
      ray = hit - org
      noisy = dmin + (dmin * c.tof_noise_frac + c.tof_noise_floor) * torch.randn_like(dmin)
      scale = (noisy / dmin.clamp(min=1e-3))[..., None]
      tp = org + ray * scale
      tok = (dmin >= c.tof_range[0]) & (dmin <= c.tof_range[1]) & \
            (torch.rand_like(dmin) > c.tof_dropout)

    # --- ray carving: a return below the ground passed through the ground plane before it
    # hit, so the region between the crossing and the hit is empty space below ground (a pit).
    # A low sensor sees only ~10 cm into a 20 cm gap from 0.6 m away, so without this the
    # perceived map holds almost no gap evidence (measured gap recall 1.6 %).
    org = md.pos_w[:, None, :]
    g = self.ground_est[:, None]
    below = ok & (hp[..., 2] < g - c.carve_depth) & (org[..., 2] > hp[..., 2] + 1e-3)
    t = ((org[..., 2] - g) / (org[..., 2] - hp[..., 2]).clamp(min=1e-3)).clamp(0.0, 1.0)
    cross = org + (hp - org) * t[..., None]
    carve = torch.stack([cross[..., 0], cross[..., 1], hp[..., 2]], -1)

    # --- store points in the drifting odometry frame ---
    s = self.slot
    self.cpts[:, s] = carve + self.drift[:, None, :]
    self.cvalid[:, s] = below
    self.pts[:, s, : self.n_mid] = hp + self.drift[:, None, :]
    self.valid[:, s, : self.n_mid] = ok
    self.pts[:, s, self.n_mid:] = tp + self.drift[:, None, :]
    self.valid[:, s, self.n_mid:] = tok
    self.slot = (s + 1) % self.K
    self.step_i += 1

    # --- new Mid-360 directions for the next step (non-repetitive scan) ---
    idx = torch.randint(0, self.pool.shape[0], (self.n_mid,), device=self.dev)
    self.mid._local_directions.copy_(self.pool[idx])

    # --- build the map in the current (drifted) robot frame ---
    # Latency = the newest latency_steps slots have not reached the map yet. The map is still
    # queried at the current odometry pose (as a real odom-frame elevation map would be).
    newest = (self.slot - 1) % self.K
    age = (newest - torch.arange(self.K, device=self.dev)) % self.K
    lat = (age >= c.latency_steps)[None, :, None]
    P = torch.cat([self.pts.view(n, -1, 3), self.cpts.view(n, -1, 3)], 1) - self.drift[:, None, :]
    V = torch.cat([(self.valid & lat).view(n, -1), (self.cvalid & lat).view(n, -1)], 1)
    base = self.robot.data.root_link_pos_w
    yaw = self.robot.data.heading_w
    dx, dy = P[..., 0] - base[:, None, 0], P[..., 1] - base[:, None, 1]
    cy, sy = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    lx, ly = cy * dx + sy * dy, -sy * dx + cy * dy
    ix = torch.round((lx - self.xs[0]) / self.res).long()
    iy = torch.round((ly - self.ys[0]) / self.res).long()
    inside = V & (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
    flat = (iy.clamp(0, self.ny - 1) * self.nx + ix.clamp(0, self.nx - 1))
    flat = torch.where(inside, flat, torch.full_like(flat, self.ny * self.nx))  # dump bin
    h = torch.full((n, self.ny * self.nx + 1), -1e3, device=self.dev)
    h.scatter_reduce_(1, flat, torch.where(inside, P[..., 2], torch.full_like(P[..., 2], -1e3)),
                      reduce="amax", include_self=True)
    # Lowest point per cell as well: an edge cell of a pit holds both rim points and wall
    # points, and the max alone hides the drop (perceived gaps were mostly missed).
    hl = torch.full((n, self.ny * self.nx + 1), 1e3, device=self.dev)
    hl.scatter_reduce_(1, flat, torch.where(inside, P[..., 2], torch.full_like(P[..., 2], 1e3)),
                       reduce="amin", include_self=True)
    cnt = torch.zeros(n, self.ny * self.nx + 1, device=self.dev)
    cnt.scatter_add_(1, flat, inside.float())
    hmap = (h[:, :-1] + self.bias[:, None]).view(n, self.ny, self.nx)
    self.map_lo = (hl[:, :-1] + self.bias[:, None]).view(n, self.ny, self.nx)
    kmap = (cnt[:, :-1] > 0).view(n, self.ny, self.nx)

    self.map_h = hmap
    self.map_k = kmap

    # --- ground under the robot from wheel kinematics (real robots know this) ---
    wz = self.robot.data.body_link_pos_w[:, self.wheel_ids, 2].mean(-1)
    self.ground_est = wz - WHEEL_RADIUS + torch.randn(n, device=self.dev) * c.ground_kin_noise

  def delayed_map(self):
    """(heights relative to estimated ground, known mask) built without the newest
    latency_steps of points."""
    return self.map_h - self.ground_est[:, None, None], self.map_k

  def low_map(self):
    """Lowest point per cell relative to the estimated ground (same mask as delayed_map)."""
    return self.map_lo - self.ground_est[:, None, None]


def extract_features(rel, known, band, scan_x, step_lo=0.05, gap_lo=-0.15, near_x=0.15,
                     gap_from_x=0.25, edge_slope=0.5, rel_low=None, min_low_rows=2, ramp_rise=None):
  """Shared step / gap feature extraction on a yaw-aligned height grid (ny, nx).

  Unknown cells never count as a step. A gap starts after known level ground, may contain
  unknown (occluded) cells, must be closed by a known surface and must contain at least one
  known cell below the ground.
  Returns a dict of per-env tensors. With known all True this matches the oracle path.
  """
  n, ny, nx = rel.shape
  dev = rel.device
  big = 1e3
  kb = known[:, band, :]
  kcol = kb.any(1)
  prof = torch.where(kb, rel[:, band, :], torch.full_like(rel[:, band, :], -big)).amax(1)
  x = scan_x.to(dev)[None, :].expand(n, -1)
  ar = torch.arange(nx, device=dev)[None, :]
  ahead = scan_x.to(dev)[None, :] >= near_x

  # Step = an EDGE, not just higher ground: the rise from the previous known column must
  # exceed step_lo and be steeper than edge_slope (pyramid slopes in training reach ~0.45,
  # i.e. 24 deg; the first teacher jumped on slopes because the old rule only tested height).
  last_known = torch.where(kcol, ar.expand(n, -1), torch.full_like(ar.expand(n, -1), -1))
  last_known = torch.cummax(last_known, dim=1).values
  prev_idx = torch.zeros_like(last_known)
  prev_idx[:, 1:] = last_known[:, :-1]
  has_prev = prev_idx >= 0
  prev_h = prof.gather(1, prev_idx.clamp(min=0))
  run = (ar - prev_idx).clamp(min=1).float() * float(scan_x[1] - scan_x[0])
  rise = prof - prev_h
  edge = has_prev & (rise > step_lo) & (rise / run > edge_slope) & (run <= 0.31)
  if ramp_rise is not None:
    # Ramp rejection : on steep slopes (0.25-0.45) the upward-biased max-per-cell map
    # pushes the local rise/run over edge_slope, and the perceived rule fired 1.5-5 jumps per
    # robot on slope_up levels 5-9 while the exact rule saw no step. A step is a riser between
    # two flat treads; a ramp keeps rising. Reject the edge at column j when
    #   post: max known height in j+2..j+4 exceeds max(h[j], h[j+1]) by > ramp_rise, or
    #   pre:  h[prev] exceeds the min known height in prev-3..prev-1 by > ramp_rise.
    # (j+1 is included in the base so a partially seen riser at j does not look like a ramp.)
    hi = torch.where(kcol, prof, torch.full_like(prof, -big))
    lo_ = torch.where(kcol, prof, torch.full_like(prof, big))
    def shift(t, k, fill):
      out = torch.full_like(t, fill)
      if k > 0:
        out[:, :-k] = t[:, k:]
      else:
        out[:, -k:] = t[:, :nx + k]
      return out
    base = torch.maximum(hi, shift(hi, 1, -big))
    post = torch.maximum(torch.maximum(shift(hi, 2, -big), shift(hi, 3, -big)), shift(hi, 4, -big))
    post_ramp = (post > -big / 2) & (post - base > ramp_rise)
    pre_min_at = torch.minimum(torch.minimum(shift(lo_, -1, big), shift(lo_, -2, big)), shift(lo_, -3, big))
    pre_min = pre_min_at.gather(1, prev_idx.clamp(min=0))
    pre_ramp = has_prev & (pre_min < big / 2) & (prev_h - pre_min > ramp_rise)
    edge = edge & ~post_ramp & ~pre_ramp
  up = edge & (prof > step_lo) & kcol & ahead
  has_up = up.any(1)
  i_up = up.float().argmax(1)
  d_up = torch.where(has_up, x.gather(1, i_up[:, None])[:, 0] - 0.06, torch.full((n,), big, device=dev))
  win = (ar >= i_up[:, None]) & (ar < i_up[:, None] + 4) & kcol
  dz_up = torch.where(win, prof, torch.full_like(prof, -big)).amax(1)

  # gap evidence uses the lowest point per cell when available (perceived maps)
  if rel_low is None:
    prof_low = prof
  else:
    # lateral consistency: a pit spans the corridor, a rough-terrain dip does not
    low_rows = (kb & (rel_low[:, band, :] < gap_lo)).sum(1)
    prof_low = torch.where(low_rows >= min_low_rows,
                           torch.where(kb, rel_low[:, band, :], torch.full_like(rel_low[:, band, :], big)).amin(1),
                           torch.full_like(prof, big))
  low = (((prof_low < gap_lo) & kcol) | ~kcol) & (scan_x.to(dev)[None, :] >= gap_from_x)
  prev_ok = torch.zeros_like(low)
  prev_ok[:, 1:] = kcol[:, :-1] & (prof[:, :-1].abs() < 0.06)
  start = low & prev_ok
  has_start = start.any(1)
  i_gap = start.float().argmax(1)
  closer = kcol & (prof > -0.08) & (ar > i_gap[:, None])
  has_end = closer.any(1)
  i_end = torch.where(has_end, closer.float().argmax(1), torch.full_like(i_gap, nx - 1))
  span = (ar >= i_gap[:, None]) & (ar < i_end[:, None])
  any_known_low = (span & kcol & (prof_low < gap_lo)).any(1)
  gap_w = (i_end - i_gap).float() * float(scan_x[1] - scan_x[0])
  # A gap needs positive evidence: at least one known cell well below the ground. Unknown
  # cells alone are not evidence (the Mid-360 point cloud is sparse ahead of the robot);
  # rays entering a pit hit its bottom or far wall, which leaves known-low cells.
  has_gap = has_start & has_end & any_known_low
  d_gap = torch.where(has_gap, x.gather(1, i_gap[:, None])[:, 0] - 0.06, torch.full((n,), big, device=dev))
  dz_far = prof.gather(1, i_end[:, None])[:, 0].clamp(min=0.0)
  return {"has_up": has_up, "d_up": d_up, "dz_up": dz_up, "has_gap": has_gap, "d_gap": d_gap,
          "gap_w": gap_w, "dz_far": dz_far,
          "feature_near": (d_up < 1.2) | (d_gap < 1.2)}
