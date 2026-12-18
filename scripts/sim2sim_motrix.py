"""Standalone MotrixSim 1.0.0 Sim2Sim verification for AMEPolicy (zero mjlab/mujoco).

Loads the wheel-leg robot MJCF directly into MotrixSim (preserving all 4 closed-loop
5-bar linkage <equality><connect> constraints natively), builds either the motion
benchmark obstacles or the RMUC2027 arena (full CAD or bundled practice field),
reconstructs the onboard Mid-360 + 8x8 ToF perception map via MotrixSim raycasts,
and runs AMEPolicy directly from checkpoints/policy.pt.

Usage:
  python scripts/sim2sim_motrix.py --suite all
  python scripts/sim2sim_motrix.py --suite rmuc --field-dir ~/rmuc2027_assets/generated
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import motrixsim as mtx
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _wrap(a: float) -> float:
  return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v: float, lo: float, hi: float) -> float:
  return lo if v < lo else (hi if v > hi else v)


def _quat_xyzw_to_mat3(q: np.ndarray) -> np.ndarray:
  x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
  xx, yy, zz = x * x, y * y, z * z
  xy, xz, yz = x * y, x * z, y * z
  wx, wy, wz = w * x, w * y, w * z
  return np.array([
    [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
    [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
    [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
  ], dtype=np.float64)


def _quat_wxyz_to_mat3(q: np.ndarray) -> np.ndarray:
  return _quat_xyzw_to_mat3(np.array([q[1], q[2], q[3], q[0]], dtype=np.float64))


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  w1, x1, y1, z1 = q1
  w2, x2, y2, z2 = q2
  return np.array([
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ], dtype=np.float64)


def _precompute_tof_dirs() -> np.ndarray:
  half = math.radians(45.0) * 0.5
  c = np.linspace(-half, half, 8)
  step = c[1] - c[0]
  so = [-step / 3.0, step / 3.0]
  out = np.zeros((64, 4, 3), dtype=np.float64)
  for ie in range(8):
    for ia in range(8):
      z = ie * 8 + ia
      k = 0
      for se in so:
        for sa in so:
          a, e = c[ia] + sa, c[ie] + se
          out[z, k] = [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), -math.sin(e)]
          k += 1
  return out


TOF_DIRS = _precompute_tof_dirs()
R_MID360_LOCAL = _quat_wxyz_to_mat3(np.array([0.9238795325112867, 0.3826834323650898, 0.0, 0.0]))
P_MID360_LOCAL = np.array([-0.065, -0.151, 0.0], dtype=np.float64)
P_GIMBAL_LOCAL = np.array([0.0, 0.0, 0.09], dtype=np.float64)
P_TOF_LOCAL = np.array([0.27, 0.0, -0.19], dtype=np.float64)

LEG_JOINTS = ("Left_front_joint", "Left_rear_joint", "Right_front_joint", "Right_rear_joint")
WHEEL_JOINTS = ("Left_Wheel_joint", "Right_Wheel_joint")
GIMBAL_JOINT = "gimbal_yaw_joint"
LOOP_SITE_PAIRS = (
  ("Left_front_site1", "Left_rear_site1"),
  ("Left_front_site2", "Left_rear_site2"),
  ("Right_front_site1", "Right_rear_site1"),
  ("Right_front_site2", "Right_rear_site2"),
)


class Handover:
  """Self-righting latch matching wheelleg/righting.py."""

  def __init__(self):
    self.reset()

  def reset(self):
    self.active = False
    self.down = 0.0
    self.good = 0.0
    self.steady = 0.0
    self.wall_good = 0.0
    self.perched = 0.0
    self.contact_age = [1.0, 1.0]

  def update(self, dt: float, up: float, wc: list[bool], body: bool, h: float, speed: float, rate: float):
    self.contact_age[0] = 0.0 if wc[0] else self.contact_age[0] + dt
    self.contact_age[1] = 0.0 if wc[1] else self.contact_age[1] + dt
    max_age = max(self.contact_age)
    min_age = min(self.contact_age)
    if not self.active:
      collapsed = body and h < 0.10 and not (wc[0] and wc[1]) and speed < 0.25 and rate < 1.0
      down = (up < 0.35 and (body or up < 0.17)) or (body and up < 0.65 and speed < 0.3 and rate < 1.0) or collapsed
      self.down = self.down + dt if down else 0.0
      if self.down >= 0.30 - 1e-6:
        self.active = True
        self.good = self.steady = self.wall_good = self.perched = 0.0
    else:
      good = up > math.cos(math.radians(22)) and max_age <= 0.100001 and not body and h > 0.12 and speed < 0.75 and rate < 2.2
      self.good = self.good + dt if good else 0.0
      steady_ok = up > 0.85 and max_age <= 0.160001 and h > 0.11 and speed < 1.05 and rate < 2.8
      self.steady = self.steady + dt if steady_ok else max(0.0, self.steady - 2.0 * dt)
      wall_ok = body and up > 0.85 and min_age <= 0.160001 and h > 0.12 and speed < 0.75 and rate < 2.2
      self.wall_good = self.wall_good + dt if wall_ok else max(0.0, self.wall_good - 2.0 * dt)
      perched_ok = up > 0.88 and min_age <= 0.160001 and h > 0.13 and speed < 0.65 and rate < 1.8
      self.perched = self.perched + dt if perched_ok else max(0.0, self.perched - 2.0 * dt)
      if self.good >= 0.50 - 1e-6 or self.steady >= 1.15 - 1e-6 or self.wall_good >= 0.65 - 1e-6 or self.perched >= 2.0 - 1e-6:
        self.active = False
        self.down = self.good = self.steady = self.wall_good = self.perched = 0.0


def _ensure_robot_xml(robot_xml: Path) -> Path:
  if not robot_xml.exists():
    from scripts.prepare_isaac import prepare
    prepare(robot_xml.parent)
  return robot_xml


def _prepare_scene_xml(robot_xml: Path, out_xml: Path, mode: str, field_dir: Path | None) -> Path:
  """Build a self-contained MotrixSim MJCF combining the wheel-leg robot and terrain."""
  tree = ET.parse(robot_xml)
  root = tree.getroot()

  # Resolve meshdir to absolute path so out_xml can live anywhere
  comp = root.find("compiler")
  if comp is None:
    comp = ET.SubElement(root, "compiler")
  mesh_dir = (robot_xml.parent / comp.get("meshdir", "meshes")).resolve()
  comp.set("meshdir", str(mesh_dir))

  opt = root.find("option")
  if opt is None:
    opt = ET.SubElement(root, "option")
  opt.set("timestep", "0.0025")

  # Ensure hip joints are truly continuous in MotrixSim (remove legacy range="-1 1")
  for j in root.findall(".//joint"):
    if j.get("name") in LEG_JOINTS:
      j.attrib.pop("range", None)
      j.set("limited", "false")

  # Style robot visual geoms to match MuJoCo/Isaac studio colors for native MotrixRender
  for body in root.findall(".//body"):
    bname = body.get("name", "")
    for g in body.findall("geom"):
      if g.get("group") != "1":
        continue
      if "Wheel" in bname:
        g.set("rgba", "0.12 0.15 0.20 1")
      elif "front" in bname or "rear" in bname:
        g.set("rgba", "0.98 0.56 0.16 1")
      elif "mid360" in bname:
        g.set("rgba", "0.06 0.84 0.80 1")
      else:
        g.set("rgba", "0.90 0.93 0.96 1")

  # Ensure equality connect solref is numerically well-conditioned (>= 2 * dt)
  for eq in root.findall(".//equality/connect"):
    eq.set("solref", "0.005 1")

  # Add native implicit PD actuators matching wheelleg/env.py:
  # legs: kp=65, kv=2, ±40 Nm; wheels: kv=1, ±5 Nm; gimbal: kp=8, kv=0.5, ±2 Nm
  act = root.find("actuator")
  if act is None:
    act = ET.SubElement(root, "actuator")
  for jn in LEG_JOINTS:
    ET.SubElement(
      act, "position",
      name=f"{jn}_pos", joint=jn, kp="65", kv="2",
      forcelimited="true", forcerange="-40 40",
    )
  for jn in WHEEL_JOINTS:
    ET.SubElement(
      act, "velocity",
      name=f"{jn}_vel", joint=jn, kv="1",
      forcelimited="true", forcerange="-5 5",
    )
  ET.SubElement(
    act, "position",
    name=f"{GIMBAL_JOINT}_pos", joint=GIMBAL_JOINT, kp="8", kv="0.5",
    forcelimited="true", forcerange="-2 2",
  )

  asset = root.find("asset")
  if asset is None:
    asset = ET.SubElement(root, "asset")
  wb = root.find("worldbody")
  ET.SubElement(
    wb, "light", pos="0 0 12", dir="0.25 -0.35 -1.0",
    diffuse="0.95 0.95 0.93", ambient="0.45 0.47 0.52",
  )

  if mode == "motion":
    # Flat ground + 20 cm step platform + 15 deg sustained side-slope lane (matching sim2sim_isaac.py)
    ET.SubElement(
      wb, "geom", name="terrain_ground", type="plane", size="60 60 0.1", pos="0 0 0",
      contype="1", conaffinity="1", friction="0.9 0.005 0.0001", rgba="0.38 0.42 0.48 1",
    )
    ET.SubElement(
      wb, "geom", name="terrain_step20cm", type="box", pos="7.0 6.0 0.10", size="3.0 2.0 0.10",
      contype="1", conaffinity="1", friction="0.9 0.005 0.0001", rgba="0.55 0.35 0.32 1",
    )
    a15 = math.radians(15.0)
    q15 = f"{math.cos(0.5 * a15):.6f} {math.sin(0.5 * a15):.6f} 0 0"
    ET.SubElement(
      wb, "geom", name="terrain_camber15deg", type="box", pos="8.0 -8.0 0.55", size="8.0 2.0 0.05",
      quat=q15, contype="1", conaffinity="1", friction="0.9 0.005 0.0001", rgba="0.35 0.50 0.65 1",
    )
  elif mode == "rmuc":
    hull_idx = 0
    vis_idx = 0
    use_external = bool(field_dir is not None and (field_dir / "collision_manifest.json").exists())
    if use_external:
      man = json.loads((field_dir / "collision_manifest.json").read_text())
      paint = frozenset((411, *range(414, 420), 421, *range(423, 430), 431, 433,
                         437, *range(440, 447), 448, 449, *range(451, 457), 458))
      for row in man["solids"]:
        sid = row["id"]
        if sid in (2, 3):
          continue
        # Clean CAD visual mesh (group=0, contype=0, conaffinity=0) matching wheelleg/field.py
        if sid in paint:
          rgba = "0.66 0.30 0.28 1" if sid >= 437 else "0.25 0.42 0.66 1"
        elif sid == 0:
          rgba = "0.30 0.33 0.36 1"
        else:
          rgba = "0.66 0.30 0.28 1" if sid % 2 else "0.25 0.42 0.66 1"
        vp = (field_dir / row["visual"]).resolve()
        vname = f"rmuc_v{sid:04d}"
        ET.SubElement(asset, "mesh", name=vname, file=str(vp))
        ET.SubElement(
          wb, "geom", name=f"vis_{vname}", type="mesh", mesh=vname,
          group="0", contype="0", conaffinity="0", rgba=rgba,
        )
        vis_idx += 1
        if sid in paint:
          continue
        # Invisible V-HACD convex collision hulls (group=3, rgba="0 0 0 0")
        for fn in row["hulls"]:
          p = (field_dir / fn).resolve()
          mname = f"rmuc_h{hull_idx}"
          ET.SubElement(asset, "mesh", name=mname, file=str(p))
          ET.SubElement(
            wb, "geom", name=f"terrain_{mname}", type="mesh", mesh=mname,
            group="3", contype="1", conaffinity="1", friction="1.0 0.005 0.0001", rgba="0 0 0 0",
          )
          hull_idx += 1
    else:
      from wheelleg.field_layout import practice_solids
      for sid, verts, _ in practice_solids():
        mname = f"rmuc_h{hull_idx}"
        rgba = "0.36 0.39 0.43 1" if sid == 0 else ("0.72 0.30 0.28 1" if sid % 2 else "0.24 0.44 0.72 1")
        vstr = " ".join(f"{x:.5g}" for x in np.asarray(verts, dtype=np.float32).ravel())
        ET.SubElement(asset, "mesh", name=mname, vertex=vstr)
        ET.SubElement(
          wb, "geom", name=f"terrain_{mname}", type="mesh", mesh=mname,
          contype="1", conaffinity="1", friction="1.0 0.005 0.0001", rgba=rgba,
        )
        hull_idx += 1

    # Add restored road visual meshes + invisible collision volumes from wheelleg/assets/rmuc2027_roads.npz
    roads_npz = REPO_ROOT / "wheelleg/assets/rmuc2027_roads.npz"
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    with np.load(roads_npz) as rd:
      for sid in (629, 630):
        # Write exact CAD visual road OBJ for clean MotrixSim rendering
        if use_external:
          rv, rf = rd[f"v{sid}"], rd[f"f{sid}"]
          robj = (out_xml.parent / f"road_v{sid}.obj").resolve()
          if not robj.exists():
            lines = [f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in rv]
            lines += [f"f {int(a)+1} {int(b)+1} {int(c)+1}\n" for a, b, c in rf]
            robj.write_text("".join(lines))
          vname = f"rmuc_v{sid:04d}"
          ET.SubElement(asset, "mesh", name=vname, file=str(robj))
          ET.SubElement(
            wb, "geom", name=f"vis_{vname}", type="mesh", mesh=vname,
            group="0", contype="0", conaffinity="0", rgba="0.34 0.36 0.38 1",
          )
          vis_idx += 1
        verts, va = rd[f"cv{sid}"], rd[f"va{sid}"]
        for k in range(len(va) - 1):
          v = verts[va[k]:va[k + 1]]
          mname = f"rmuc_h{hull_idx}"
          vstr = " ".join(f"{x:.5g}" for x in v.ravel())
          ET.SubElement(asset, "mesh", name=mname, vertex=vstr)
          ET.SubElement(
            wb, "geom", name=f"terrain_{mname}", type="mesh", mesh=mname,
            group="3" if use_external else "0",
            contype="1", conaffinity="1", friction="1.0 0.005 0.0001",
            rgba="0 0 0 0" if use_external else "0.38 0.41 0.46 1",
          )
          hull_idx += 1
    print(f"[RMUC] Prepared {hull_idx} collision hulls + {vis_idx} CAD visual meshes for MotrixSim ({field_dir or 'bundled practice field'})", flush=True)
  else:
    raise ValueError(f"Unknown mode: {mode}")

  out_xml.parent.mkdir(parents=True, exist_ok=True)
  tree.write(out_xml, encoding="utf-8")
  return out_xml


class MotrixWheelLegRunner:
  """Zero-mjlab MotrixSim 1.0.0 runner for AMEPolicy."""

  def __init__(self, scene_xml: Path, ckpt_path: str):
    t0 = time.perf_counter()
    self.model = mtx.load_model(str(scene_xml))
    print(f"[MotrixSim] Loaded {scene_xml.name} ({self.model.num_geoms} geoms, dt={self.model.options.timestep:.4f}s) in {time.perf_counter()-t0:.2f}s", flush=True)
    self.model.options.max_iterations = 80
    self.model.reports.contacting_geoms = True
    mtx.low.enable_immediate_raycast(self.model)
    self.data = mtx.SceneData(self.model)
    self.model.forward_kinematic(self.data)
    self.init_dof_pos = np.asarray(self.data.dof_pos, dtype=np.float32).copy()

    # Link, joint, site, and geom indices
    self.base_link_idx = self.model.get_link_index("base_link")
    self.lw_link_idx = self.model.get_link_index("Left_Wheel_link")
    self.rw_link_idx = self.model.get_link_index("Right_Wheel_link")

    jnames = list(self.model.joint_names)
    q_map = {n: int(self.model.joint_dof_pos_indices[i]) for i, n in enumerate(jnames)}
    v_map = {n: int(self.model.joint_dof_vel_indices[i]) for i, n in enumerate(jnames)}
    self.leg_q_idx = [q_map[n] for n in LEG_JOINTS]
    self.leg_v_idx = [v_map[n] for n in LEG_JOINTS]
    self.leg_default_pos = self.init_dof_pos[self.leg_q_idx].astype(np.float64).copy()
    self.whl_q_idx = [q_map[n] for n in WHEEL_JOINTS]
    self.whl_v_idx = [v_map[n] for n in WHEEL_JOINTS]
    self.gim_q_idx = q_map[GIMBAL_JOINT]
    self.gim_v_idx = v_map[GIMBAL_JOINT]

    self.loop_sites = [(self.model.get_site(s1), self.model.get_site(s2)) for s1, s2 in LOOP_SITE_PAIRS]
    self.lw_geom_idx = self.model.get_geom_index("Left_Wheel_joint_collision")
    self.rw_geom_idx = self.model.get_geom_index("Right_Wheel_joint_collision")
    self.base_col_indices = [
      self.model.get_geom_index(f"base_col{i}")
      for i in range(6)
      if f"base_col{i}" in self.model.geom_names
    ]
    self.robot_geom_ids = frozenset(
      i for i, gn in enumerate(self.model.geom_names) if not gn.startswith("terrain_")
    )

    # Load AMEPolicy directly in PyTorch
    from wheelleg.ame import AMEPolicy
    self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=self.dev, weights_only=True)
    self.net = AMEPolicy().to(self.dev)
    self.net.load_state_dict(ck["actor"])
    self.net.eval()

    # Mid-360 ray pool
    self.mid_pool = np.load(REPO_ROOT / "wheelleg/assets/mid360_pool.npy").astype(np.float64)
    self.rng = np.random.default_rng(42)

    self.K_BUF = 20
    self.N_MID = 192
    self.N_TOF = 64
    self.R_TOT = self.N_MID + self.N_TOF
    self.reset_buffers()

  def reset_buffers(self):
    self.pts_buf = np.zeros((self.K_BUF, self.R_TOT, 3), dtype=np.float32)
    self.val_buf = np.zeros((self.K_BUF, self.R_TOT), dtype=bool)
    self.cpts_buf = np.zeros((self.K_BUF, self.N_MID, 3), dtype=np.float32)
    self.cval_buf = np.zeros((self.K_BUF, self.N_MID), dtype=bool)
    self.slot = 0
    self.step_i = 0
    self.ground_est_prev = 0.0
    self.h_state = torch.zeros(2, 1, 384, device=self.dev)
    self.last_act = np.zeros(6, dtype=np.float32)
    self.hist_dims = [3, 3, 4, 4, 2, 6, 3]
    self.hist_data = [np.zeros((6, d), dtype=np.float32) for d in self.hist_dims]
    self.mode = 0
    self.phi_g = 0.0
    self.prev_phi_g = 0.0
    self.err_int = 0.0
    self.wz_cmd = 0.0
    self.spin_dir = 1
    self.handover = Handover()
    self._wc = [False, False]
    self._body_col = False

  def reset_pose(self, pos, yaw_rad: float = 0.0, tilt_quat_wxyz=None):
    self.reset_buffers()
    self.data.reset(self.model)
    q_yaw = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)
    q_wxyz = _quat_mul_wxyz(q_yaw, tilt_quat_wxyz) if tilt_quat_wxyz is not None else q_yaw
    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float32)

    dof_p = self.init_dof_pos.copy()
    dof_p[0:3] = np.asarray(pos, dtype=np.float32)
    dof_p[3:7] = q_xyzw
    self.data.set_dof_pos(dof_p, self.model)
    self.data.set_dof_vel(np.zeros(self.model.num_dof_vel, dtype=np.float32))
    self.data.actuator_ctrls = np.zeros(self.model.num_actuators, dtype=np.float32)
    self.model.forward_kinematic(self.data)

    self.phi_g = _wrap(yaw_rad)
    self.prev_phi_g = self.phi_g

  def check_loop_errors_mm(self) -> list[float]:
    errs = []
    for s1, s2 in self.loop_sites:
      p1 = np.asarray(s1.get_pose(self.data)[:3], dtype=np.float64)
      p2 = np.asarray(s2.get_pose(self.data)[:3], dtype=np.float64)
      errs.append(float(np.linalg.norm(p1 - p2) * 1000.0))
    return errs

  def _cast_terrain_ray(self, origin: np.ndarray, direction: np.ndarray, max_dist: float) -> float:
    cur_orig = origin
    traveled = 0.0
    for _ in range(4):
      rem = max_dist - traveled
      if rem <= 1e-4:
        return -1.0
      dist, _, cid = self.model.raycast_closest(self.data, cur_orig, direction, rem)
      cid_i = int(cid)
      if cid_i < 0:
        return -1.0
      d_val = float(dist)
      if cid_i not in self.robot_geom_ids:
        total = traveled + d_val
        return total if 1e-4 < total < max_dist else -1.0
      step_past = d_val + 0.006
      traveled += step_past
      cur_orig = origin + direction * traveled
    return -1.0

  def _query_contacts(self) -> tuple[list[bool], bool]:
    cq = self.model.get_contact_query(self.data)
    lw_c = len(cq.contacting_geoms(self.lw_geom_idx)) > 0
    rw_c = len(cq.contacting_geoms(self.rw_geom_idx)) > 0
    body_c = any(len(cq.contacting_geoms(gid)) > 0 for gid in self.base_col_indices)
    return [lw_c, rw_c], body_c

  def get_root_pos(self) -> np.ndarray:
    return np.asarray(self.model.get_link_poses(self.data, [self.base_link_idx])[0, :3], dtype=np.float64)

  def step(self, raw_v: float = 0.0, target_phi: float | None = None, spin_btn: bool = False, use_policy: bool = True):
    dt = 0.02
    poses = self.model.get_link_poses(self.data, [self.base_link_idx, self.lw_link_idx, self.rw_link_idx])
    pos = np.asarray(poses[0, :3], dtype=np.float64)
    R_wb = _quat_xyzw_to_mat3(poses[0, 3:7])
    heading = math.atan2(R_wb[1, 0], R_wb[0, 0])
    grav_b = np.array([-R_wb[2, 0], -R_wb[2, 1], -R_wb[2, 2]], dtype=np.float64)
    up = float(-grav_b[2])

    lin_vel_w = np.asarray(self.model.get_link_linear_velocities(self.data, [self.base_link_idx])[0], dtype=np.float64)
    ang_vel_w = np.asarray(self.model.get_link_angular_velocities(self.data, [self.base_link_idx])[0], dtype=np.float64)
    lin_vel_b = R_wb.T @ lin_vel_w
    ang_vel_b = R_wb.T @ ang_vel_w

    zl, zr = float(poses[1, 2]), float(poses[2, 2])
    h_clear = float(pos[2] - 0.5 * (zl + zr))
    lin_spd = float(np.linalg.norm(lin_vel_w))
    ang_spd = float(np.linalg.norm(ang_vel_b))
    wc = list(self._wc)
    body_col = bool(self._body_col)

    self.handover.update(dt, up, wc, body_col, h_clear, lin_spd, ang_spd)
    if self.handover.active:
      self.phi_g = _wrap(heading)
      self.prev_phi_g = self.phi_g
      self.err_int = 0.0
      self.wz_cmd = 0.0
    elif target_phi is not None:
      self.phi_g = _wrap(target_phi)

    eff_v = 0.0 if self.handover.active else raw_v
    eff_spin = spin_btn and not self.handover.active
    err = _wrap(self.phi_g - heading)

    if eff_spin and self.mode != 1:
      self.spin_dir = 1 if err >= 0 else -1
      self.mode = 1
    elif not eff_spin and self.mode == 1:
      self.mode = 2
    elif self.mode == 2 and abs(err) < math.radians(8.0) and abs(ang_vel_b[2]) < 0.6:
      self.mode = 0

    dphi = _wrap(self.phi_g - self.prev_phi_g)
    self.prev_phi_g = self.phi_g
    phi_dot = _clamp(dphi / dt, -10.0, 10.0) if abs(dphi) <= 0.35 else 0.0
    wz_now = float(ang_vel_b[2])
    if self.mode == 0 and not self.handover.active and up > 0.55:
      if err * self.err_int < 0:
        self.err_int = 0.0
      self.err_int = _clamp(self.err_int + err * dt, -0.18, 0.18)
    else:
      self.err_int = 0.0
    follow_wz = _clamp(11.0 * err + 1.2 * self.err_int + 2.4 * (phi_dot - wz_now) + 1.0 * phi_dot, -10.0, 10.0)
    tgt_wz = self.spin_dir * 5.0 if self.mode == 1 else follow_wz
    slew = (150.0 if self.mode == 0 else 5.0) * dt
    self.wz_cmd += _clamp(tgt_wz - self.wz_cmd, -slew, slew)
    if self.mode == 2 and math.copysign(1.0, self.wz_cmd) != math.copysign(1.0, err) and abs(self.wz_cmd) < 1.0:
      self.wz_cmd = follow_wz
    cosd = math.cos(err)
    vx_cmd = eff_v * (max(0.0, cosd) if self.mode == 0 else cosd)

    # -------- Perception: Mid-360 + ToF via MotrixSim raycasts --------
    dof_p = np.asarray(self.data.dof_pos, dtype=np.float64)
    dof_v = np.asarray(self.data.dof_vel, dtype=np.float64)
    q_gim = float(dof_p[self.gim_q_idx])
    cg, sg = math.cos(q_gim), math.sin(q_gim)
    R_gim = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_mid = R_wb @ R_gim @ R_MID360_LOCAL
    p_mid = pos + R_wb @ (P_GIMBAL_LOCAL + R_gim @ P_MID360_LOCAL)
    p_tof = pos + R_wb @ P_TOF_LOCAL

    idx_pool = self.rng.integers(0, len(self.mid_pool), size=self.N_MID)
    mid_dirs_w = self.mid_pool[idx_pool] @ R_mid.T
    s = self.slot
    for i in range(self.N_MID):
      d = mid_dirs_w[i]
      dist = self._cast_terrain_ray(p_mid, d, 8.0)
      if dist > 0.0:
        hp = p_mid + d * dist
        rel_b = R_wb.T @ (hp - pos)
        in_self = (-0.36 < rel_b[0] < 0.33) and (-0.30 < rel_b[1] < 0.30) and (-0.34 < rel_b[2] < 0.32)
        if in_self:
          self.val_buf[s, i] = False
          self.cval_buf[s, i] = False
          continue
        self.pts_buf[s, i] = hp
        self.val_buf[s, i] = True
        if hp[2] < self.ground_est_prev - 0.05 and p_mid[2] > hp[2] + 1e-3:
          tc = _clamp((p_mid[2] - self.ground_est_prev) / max(p_mid[2] - hp[2], 1e-3), 0.0, 1.0)
          self.cpts_buf[s, i, 0] = p_mid[0] + (hp[0] - p_mid[0]) * tc
          self.cpts_buf[s, i, 1] = p_mid[1] + (hp[1] - p_mid[1]) * tc
          self.cpts_buf[s, i, 2] = hp[2]
          self.cval_buf[s, i] = True
        else:
          self.cval_buf[s, i] = False
      else:
        self.val_buf[s, i] = False
        self.cval_buf[s, i] = False

    sub_ray = self.step_i & 3
    tof_dirs_w = TOF_DIRS[:, sub_ray, :] @ R_wb.T
    tof_obs = np.ones(self.N_TOF, dtype=np.float32)
    store_tof = (self.step_i % 4 == 0)
    for z in range(self.N_TOF):
      d = tof_dirs_w[z]
      dist = self._cast_terrain_ray(p_tof, d, 3.5)
      best_d = dist if dist > 0.0 else 3.5
      tof_obs[z] = _clamp(best_d / 3.5, 0.0, 1.0)
      if store_tof and 0.02 <= best_d < 3.49:
        self.pts_buf[s, self.N_MID + z] = p_tof + d * best_d
        self.val_buf[s, self.N_MID + z] = True
      else:
        self.val_buf[s, self.N_MID + z] = False

    self.slot = (self.slot + 1) % self.K_BUF
    self.step_i += 1

    # Delayed 9x25x3 local elevation map (latency = 3 steps)
    newest = (self.slot - 1) % self.K_BUF
    ages = (newest - np.arange(self.K_BUF)) % self.K_BUF
    valid_slots = ages >= 3
    pts_list = []
    if np.any(valid_slots):
      m1 = self.val_buf[valid_slots]
      if np.any(m1):
        pts_list.append(self.pts_buf[valid_slots][m1])
      m2 = self.cval_buf[valid_slots]
      if np.any(m2):
        pts_list.append(self.cpts_buf[valid_slots][m2])

    map_hi = np.full(225, -1e3, dtype=np.float32)
    map_lo = np.full(225, 1e3, dtype=np.float32)
    map_kn = np.zeros(225, dtype=bool)
    if pts_list:
      pts = np.concatenate(pts_list, axis=0)
      dx = pts[:, 0] - pos[0]
      dy = pts[:, 1] - pos[1]
      cy, sy = math.cos(heading), math.sin(heading)
      lx = cy * dx + sy * dy
      ly = -sy * dx + cy * dy
      ix = np.rint((lx + 0.6) * 10.0).astype(np.int32)
      iy = np.rint((ly + 0.4) * 10.0).astype(np.int32)
      ok = (ix >= 0) & (ix < 25) & (iy >= 0) & (iy < 9)
      if np.any(ok):
        ci = iy[ok] * 25 + ix[ok]
        pz = pts[ok, 2]
        map_kn[ci] = True
        np.maximum.at(map_hi, ci, pz)
        np.minimum.at(map_lo, ci, pz)

    ground_est = 0.5 * (zl + zr) - 0.058
    self.ground_est_prev = ground_est
    pmap = np.zeros(739, dtype=np.float32)
    pmap[:225] = np.where(map_kn, np.clip(map_hi - ground_est, -0.5, 0.5), 0.0)
    pmap[225:450] = np.where(map_kn, np.clip(map_lo - ground_est, -0.5, 0.5), 0.0)
    pmap[450:675] = map_kn.astype(np.float32)
    pmap[675:] = tof_obs

    # -------- Proprioception 6-frame history (150-D) --------
    q_leg = dof_p[self.leg_q_idx] - self.leg_default_pos
    dq_leg = dof_v[self.leg_v_idx]
    dq_whl = dof_v[self.whl_v_idx]
    cur_terms = [
      ang_vel_b.astype(np.float32),
      grav_b.astype(np.float32),
      np.array([_wrap(float(q)) for q in q_leg], dtype=np.float32),
      (dq_leg * 0.1).astype(np.float32),
      (dq_whl * 0.05).astype(np.float32),
      self.last_act.copy(),
      np.array([vx_cmd, 0.0, self.wz_cmd], dtype=np.float32),
    ]
    is_first = (self.step_i == 1)
    prop_parts = []
    for buf, v in zip(self.hist_data, cur_terms):
      if is_first:
        buf[:] = v[None, :]
      else:
        buf[:-1] = buf[1:]
        buf[-1] = v
      prop_parts.append(buf.ravel())
    prop = np.concatenate(prop_parts, axis=0)

    # -------- Extra (36-D) --------
    extra = np.zeros(36, dtype=np.float32)
    extra[0:3] = grav_b
    extra[3:6] = np.clip(ang_vel_b * 0.2, -4.0, 4.0)
    extra[6:10] = np.sin(q_leg)
    extra[10:14] = np.cos(q_leg)
    extra[14:18] = np.clip(dq_leg * 0.1, -4.0, 4.0)
    extra[18:20] = np.clip(dq_whl * 0.035, -4.0, 4.0)
    extra[20] = 1.0 if wc[0] else 0.0
    extra[21] = 1.0 if wc[1] else 0.0
    extra[22] = 1.0 if body_col else 0.0
    extra[23] = h_clear
    extra[24:30] = np.clip(self.last_act, -1.5, 1.5)
    extra[30] = eff_v / 3.6
    extra[31] = math.sin(err)
    extra[32] = math.cos(err)
    extra[33] = 1.0 if eff_spin else 0.0
    extra[34] = _clamp(self.wz_cmd, -4.5, 4.5) / 5.0
    extra[35] = 1.0 if self.mode == 2 else 0.0

    # -------- AMEPolicy Policy Inference --------
    self.last_pmap = pmap.copy()
    self.last_ground_est = float(ground_est)
    if use_policy:
      with torch.inference_mode():
        p_t = torch.from_numpy(prop).to(self.dev).unsqueeze(0).clamp(-8.0, 8.0)
        hist_v = p_t[:, -18:].reshape(-1, 6, 3).clone()
        hist_v[:, :, 0] = float(extra[30]) * 3.6
        p_t[:, -18:] = hist_v.reshape(-1, 18)
        raw = torch.cat((
          p_t,
          torch.from_numpy(pmap).to(self.dev).unsqueeze(0).clamp(-10.0, 10.0),
          torch.from_numpy(extra).to(self.dev).unsqueeze(0).clamp(-10.0, 10.0),
        ), dim=1).unsqueeze(1)
        a_out, _, self.h_state = self.net(raw, self.h_state)
        self.last_act = a_out[0, 0].clamp(-1.5, 1.5).cpu().numpy()

      # Roll-safe wheel-differential yaw assist
      if self.mode == 0 and not self.handover.active and up > 0.75:
        demand = _clamp(max((abs(err) - 0.06) / 0.14, (abs(phi_dot) - 0.15) / 0.35), 0.0, 1.0)
        roll_safe = _clamp((0.35 - abs(float(grav_b[1]))) / 0.15, 0.0, 1.0)
        du = _clamp(demand * roll_safe * 0.24 * (self.wz_cmd - wz_now), -1.0, 1.0)
        self.last_act[4] = _clamp(float(self.last_act[4]) + du, -1.5, 1.5)
        self.last_act[5] = _clamp(float(self.last_act[5]) - du, -1.5, 1.5)
    else:
      self.last_act[:] = 0.0

    # -------- 8 MotrixSim Substeps (400 Hz) with Native Implicit PD Actuators --------
    hip_scale = math.pi / 1.5
    w_tgt_l = float(self.last_act[4]) * 48.0
    w_tgt_r = -float(self.last_act[5]) * 48.0
    sphi, cphi = math.sin(self.phi_g), math.cos(self.phi_g)

    wc_any = [False, False]
    body_any = False
    ctrl = np.zeros(7, dtype=np.float32)

    for _ in range(8):
      qp = self.data.dof_pos
      if use_policy:
        for i in range(4):
          q_cur = float(qp[self.leg_q_idx[i]])
          ctrl[i] = q_cur + _wrap(float(self.last_act[i]) * hip_scale + float(self.leg_default_pos[i]) - q_cur)
        ctrl[4] = w_tgt_l
        ctrl[5] = w_tgt_r

        bp = self.model.get_link_poses(self.data, [self.base_link_idx])[0]
        Rm = _quat_xyzw_to_mat3(bp[3:7])
        wb = Rm.T @ np.asarray(self.model.get_link_angular_velocities(self.data, [self.base_link_idx])[0], dtype=np.float64)
        sx = -Rm[0, 0] * sphi + Rm[1, 0] * cphi
        sy_g = -Rm[0, 1] * sphi + Rm[1, 1] * cphi
        sz = -Rm[0, 2] * sphi + Rm[1, 2] * cphi
        rate = _clamp(-wb[2] + sz * (sx * wb[0] + sy_g * wb[1]) / max(sx * sx + sy_g * sy_g, 0.16), -8.0, 8.0)
        gain = _clamp((Rm[2, 2] - 0.37) / 0.25, 0.0, 1.0)
        g_cur = float(qp[self.gim_q_idx])
        g_err = _wrap(math.atan2(-sx, sy_g) - g_cur)
        ctrl[6] = g_cur + gain * _clamp(g_err + (dt * 0.5 + 0.006) * rate, -0.85, 0.85)
      else:
        # Free-fall initialization: hold current joint targets so torque ~ 0
        for i in range(4):
          ctrl[i] = float(qp[self.leg_q_idx[i]])
        ctrl[4] = 0.0
        ctrl[5] = 0.0
        ctrl[6] = float(qp[self.gim_q_idx])

      self.data.actuator_ctrls = ctrl
      self.model.step(self.data)
      sub_wc, sub_body = self._query_contacts()
      wc_any[0] = wc_any[0] or sub_wc[0]
      wc_any[1] = wc_any[1] or sub_wc[1]
      body_any = body_any or sub_body

    # Record 6-D actuator torque [LF, LR, RF, RR, WL, WR] (N*m) matching implicit PD gains
    qp_end = np.asarray(self.data.dof_pos, dtype=np.float64)
    qv_end = np.asarray(self.data.dof_vel, dtype=np.float64)
    tau6 = np.zeros(6, dtype=np.float32)
    if use_policy:
      for i in range(4):
        err_i = _wrap(float(self.last_act[i]) * hip_scale + float(self.leg_default_pos[i]) - float(qp_end[self.leg_q_idx[i]]))
        tau6[i] = _clamp(65.0 * err_i - 2.0 * float(qv_end[self.leg_v_idx[i]]), -40.0, 40.0)
      tau6[4] = _clamp(1.0 * (w_tgt_l - float(qv_end[self.whl_v_idx[0]])), -5.0, 5.0)
      tau6[5] = _clamp(1.0 * (w_tgt_r - float(qv_end[self.whl_v_idx[1]])), -5.0, 5.0)
    self.last_tau = tau6

    self._wc = wc_any
    self._body_col = body_any
    return dict(
      pos=pos, heading=heading, up=up, vx=float(lin_vel_b[0]),
      roll_deg=math.degrees(math.asin(_clamp(abs(float(grav_b[1])), 0.0, 1.0))),
      wc=wc, body=body_col, h=h_clear, handover=self.handover.active,
    )


def run_motion_suite(robot_xml: Path, ckpt_path: str):
  print("\n================ MOTRIXSIM 1.0.0 CORE SIM2SIM ================", flush=True)
  scene_xml = _prepare_scene_xml(robot_xml, REPO_ROOT / "out/motrix/motion_scene.xml", "motion", None)
  sim = MotrixWheelLegRunner(scene_xml, ckpt_path)

  # Test 1: Flat stand + Sprint (+3.6 m/s) + Hard Brake (0.0 m/s)
  sim.reset_pose((0.0, 0.0, 0.33), yaw_rad=0.0)
  for _ in range(40):
    sim.step(0.0, 0.0)
  vx_list, roll_list, min_up = [], [], 1.0
  for k in range(200):  # 4.0 s sprint
    st = sim.step(3.6, 0.0)
    if k >= 50:
      vx_list.append(st["vx"])
      roll_list.append(st["roll_deg"])
    min_up = min(min_up, st["up"])
  brake_min_up = 1.0
  for _ in range(75):  # 1.5 s hard brake
    st = sim.step(0.0, 0.0)
    brake_min_up = min(brake_min_up, st["up"])
  loop_err = max(sim.check_loop_errors_mm())
  print(
    f"[1. Flat Sprint + Brake] avg_vx={np.mean(vx_list):.2f} m/s, max_vx={np.max(vx_list):.2f} m/s, "
    f"avg_roll={np.mean(roll_list):.2f} deg, min_up={min_up:.2f}, brake_min_up={brake_min_up:.2f}, "
    f"max_loop_err={loop_err:.2f} mm",
    flush=True,
  )

  # Test 2: Flat Reverse (-2.8 m/s)
  sim.reset_pose((0.0, 0.0, 0.33), yaw_rad=0.0)
  for _ in range(35):
    sim.step(0.0, 0.0)
  rvx, rmin_up = [], 1.0
  for k in range(175):
    st = sim.step(-2.8, 0.0)
    if k >= 35:
      rvx.append(st["vx"])
    rmin_up = min(rmin_up, st["up"])
  print(
    f"[2. Flat Reverse -2.8 ] avg_vx={np.mean(rvx):.2f} m/s, min_vx={np.min(rvx):.2f} m/s, min_up={rmin_up:.2f}",
    flush=True,
  )

  # Test 3: 90 deg Gimbal-Following Turn
  sim.reset_pose((0.0, 0.0, 0.33), yaw_rad=0.0)
  for _ in range(35):
    sim.step(0.0, 0.0)
  tgt = math.pi * 0.5
  max_hdg = 0.0
  for _ in range(120):
    st = sim.step(0.0, tgt)
    max_hdg = max(max_hdg, st["heading"])
  overshoot_deg = max(0.0, math.degrees(max_hdg - tgt))
  final_err_deg = abs(math.degrees(_wrap(st["heading"] - tgt)))
  print(
    f"[3. Gimbal 90 deg Turn] final_err={final_err_deg:.2f} deg, overshoot={overshoot_deg:.2f} deg, up={st['up']:.2f}",
    flush=True,
  )

  # Test 4: 20 cm Step Climb
  sim.reset_pose((1.8, 6.0, 0.33), yaw_rad=0.0)
  for _ in range(40):
    sim.step(0.0, 0.0)
  climbed = False
  max_z = 0.0
  for _ in range(200):
    st = sim.step(3.6, 0.0)
    max_z = max(max_z, st["pos"][2])
    if st["pos"][0] > 4.6 and st["pos"][2] > 0.44 and st["up"] > 0.85:
      climbed = True
  print(
    f"[4. 20 cm Step Climb  ] climbed={climbed}, end_x={st['pos'][0]:.2f} m, end_z={st['pos'][2]:.2f} m, "
    f"max_z={max_z:.2f} m, end_up={st['up']:.2f}",
    flush=True,
  )

  # Test 5: 15 deg Sustained Side-Slope (Camber) Roll Leveling
  sim.reset_pose((2.0, -8.0, 0.90), yaw_rad=0.0)
  for _ in range(45):
    sim.step(0.0, 0.0)
  c_rolls, c_vx, c_min_up = [], [], 1.0
  for k in range(180):
    st = sim.step(2.4, 0.0)
    if k >= 40:
      c_rolls.append(st["roll_deg"])
      c_vx.append(st["vx"])
    c_min_up = min(c_min_up, st["up"])
  print(
    f"[5. 15 deg Side-Slope ] avg_roll={np.mean(c_rolls):.2f} deg (slope=15 deg), avg_vx={np.mean(c_vx):.2f} m/s, "
    f"min_up={c_min_up:.2f}, end_x={st['pos'][0]:.2f} m",
    flush=True,
  )

  # Test 6: Arbitrary-Pose In-Place Self-Righting (4 poses)
  poses = [
    ("left_98",    (1.0, 0.0, 0.0),  98.0),
    ("front_101",  (0.0, 1.0, 0.0), 101.0),
    ("back_101",   (0.0, -1.0, 0.0), 101.0),
    ("upside_179", (1.0, 0.0, 0.0), 179.0),
  ]
  won_cnt = 0
  for name, axis, deg in poses:
    rad = math.radians(deg) * 0.5
    tq = np.array([math.cos(rad), axis[0] * math.sin(rad), axis[1] * math.sin(rad), 0.0], dtype=np.float64)
    sim.reset_pose((0.0, 0.0, 0.45), yaw_rad=0.0, tilt_quat_wxyz=tq)
    for _ in range(30):
      sim.step(0.0, 0.0, use_policy=False)
    start_xy = sim.get_root_pos()[:2].copy()
    ok_t = None
    upright_s = 0.0
    for k in range(250):
      st = sim.step(0.0, None, use_policy=True)
      if st["up"] > 0.90 and not st["body"] and st["h"] > 0.14:
        upright_s += 0.02
      else:
        upright_s = 0.0
      if upright_s >= 0.50 and ok_t is None:
        ok_t = (k + 1) * 0.02
        break
    disp = float(np.linalg.norm(sim.get_root_pos()[:2] - start_xy))
    if ok_t is not None:
      won_cnt += 1
    print(
      f"[6. Self-Right {name:10s}] righted={ok_t is not None}, t={ok_t if ok_t else 5.0:.2f} s, "
      f"disp={disp:.2f} m, end_up={st['up']:.2f}, handover_active={st['handover']}",
      flush=True,
    )
  print(f"[6. Self-Right Summary] {won_cnt}/{len(poses)} poses righted in MotrixSim!", flush=True)


def run_rmuc_suite(robot_xml: Path, ckpt_path: str, field_dir: Path | None):
  print("\n================ MOTRIXSIM 1.0.0 RMUC2027 SIM2SIM ================", flush=True)
  scene_xml = _prepare_scene_xml(robot_xml, REPO_ROOT / "out/motrix/rmuc_scene.xml", "rmuc", field_dir)
  sim = MotrixWheelLegRunner(scene_xml, ckpt_path)

  trials = [
    ("Road Wall (low)",     (-9.78, -1.80, 0.28),  -89.0,  3.6, 3.0),
    ("Fortress Stairs",     (-6.20,  0.00, 0.35),    0.0,  3.6, 4.0),
    ("Narrow Beam Hurdle",  ( 2.15, -7.05, 0.38),  180.0,  3.6, 4.5),
    ("Highland Climb",      (-4.14,  3.79, 0.26),  -40.0,  3.6, 5.5),
    ("Road Reverse (-2.8)", (-9.78, -2.83, 0.28),  -89.0, -2.8, 3.5),
  ]
  for name, pos, yaw_deg, v_cmd, dur_s in trials:
    yaw_r = math.radians(yaw_deg)
    sim.reset_pose(pos, yaw_rad=yaw_r)
    for _ in range(40):
      sim.step(0.0, yaw_r)
    p0 = sim.get_root_pos().copy()
    max_z = float(p0[2])
    vx_list = []
    n_steps = int(round(dur_s / 0.02))
    for k in range(n_steps):
      st = sim.step(v_cmd, yaw_r)
      max_z = max(max_z, float(st["pos"][2]))
      if k >= 25:
        vx_list.append(st["vx"])
    p1 = sim.get_root_pos()
    dist = float(np.linalg.norm(p1[:2] - p0[:2]))
    dz = max_z - float(p0[2])
    survived = (st["up"] > 0.70)
    loop_err = max(sim.check_loop_errors_mm())
    print(
      f"[RMUC {name:20s}] surv={survived} dist={dist:5.2f} m, max_dz=+{dz:.2f} m, "
      f"avg_vx={np.mean(vx_list):+5.2f} m/s, end=({p1[0]:+5.2f},{p1[1]:+5.2f},{p1[2]:+4.2f}), "
      f"end_up={st['up']:.2f}, loop_err={loop_err:.2f} mm",
      flush=True,
    )


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--suite", choices=["motion", "rmuc", "all"], default="all")
  ap.add_argument("--ckpt", default=str(REPO_ROOT / "checkpoints/policy.pt"))
  ap.add_argument("--robot-xml", type=Path, default=REPO_ROOT / "out/isaac/robot.xml")
  ap.add_argument("--field-dir", type=Path, default=os.environ.get("WL_FIELD_DIR") or None,
                  help="Optional external CAD directory. Defaults to the bundled practice field.")
  args = ap.parse_args()

  robot_xml = _ensure_robot_xml(args.robot_xml)
  if args.suite in ("motion", "all"):
    run_motion_suite(robot_xml, args.ckpt)
  if args.suite in ("rmuc", "all"):
    run_rmuc_suite(robot_xml, args.ckpt, args.field_dir)


if __name__ == "__main__":
  main()
