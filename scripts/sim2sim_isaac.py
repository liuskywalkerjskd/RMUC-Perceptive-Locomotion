"""Standalone Isaac Sim 4.5.0 (PhysX) Sim2Sim verification for AMEPolicy (zero mjlab/mjwarp).

Converts the wheel-leg robot MJCF to USD, adds the 4 closed-loop 5-bar linkage
constraints as PhysX SphericalJoints (excludeFromArticulation=True), reconstructs
the onboard Mid-360 + 8x8 ToF perception map via PhysX raycasts, and runs
AMEPolicy directly from checkpoints/policy.pt.

Usage (must be launched via Isaac Sim's python.sh):
  env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV "$ISAACSIM_PATH/python.sh" \\
      scripts/sim2sim_isaac.py --suite motion
  env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV "$ISAACSIM_PATH/python.sh" \\
      scripts/sim2sim_isaac.py --suite rmuc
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

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _wrap(a: float) -> float:
  return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v: float, lo: float, hi: float) -> float:
  return lo if v < lo else (hi if v > hi else v)


def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
  w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
  xx, yy, zz = x * x, y * y, z * z
  xy, xz, yz = x * y, x * z, y * z
  wx, wy, wz = w * x, w * y, w * z
  return np.array([
    [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
    [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
    [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
  ], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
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
R_MID360_LOCAL = _quat_to_mat3(np.array([0.9238795325112867, 0.3826834323650898, 0.0, 0.0]))
P_MID360_LOCAL = np.array([-0.065, -0.151, 0.0], dtype=np.float64)
P_GIMBAL_LOCAL = np.array([0.0, 0.0, 0.09], dtype=np.float64)
P_TOF_LOCAL = np.array([0.27, 0.0, -0.19], dtype=np.float64)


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


def parse_robot_xml(xml_path: str):
  tree = ET.parse(xml_path)
  root = tree.getroot()
  site_info = {}
  joint_info = {}

  def walk(el, body_name=None):
    if el.tag == "body":
      body_name = el.attrib.get("name")
    elif el.tag == "site" and body_name:
      pos = [float(x) for x in el.attrib.get("pos", "0 0 0").split()]
      site_info[el.attrib["name"]] = (body_name, pos)
    elif el.tag == "joint" and "name" in el.attrib:
      name = el.attrib["name"]
      ref = float(el.attrib.get("ref", "0"))
      rng = el.attrib.get("range")
      lim = [float(x) for x in rng.split()] if rng else None
      joint_info[name] = (ref, lim)
    for c in el:
      walk(c, body_name)

  walk(root)
  loops = [(eq.attrib["name"], eq.attrib["site1"], eq.attrib["site2"]) for eq in root.findall(".//equality/connect")]
  return site_info, joint_info, loops


def add_box_collider(stage, path: str, pos, size, quat_wxyz=(1.0, 0.0, 0.0, 0.0), color=(0.45, 0.50, 0.56), friction=0.9):
  from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
  cube = UsdGeom.Cube.Define(stage, path)
  cube.CreateSizeAttr(1.0)
  xf = UsdGeom.Xformable(cube)
  xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
  xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
    Gf.Quatd(float(quat_wxyz[0]), Gf.Vec3d(float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])))
  )
  xf.AddScaleOp().Set(Gf.Vec3d(*[float(v) for v in size]))
  cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
  UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
  from pxr import PhysxSchema
  pcol = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
  pcol.CreateContactOffsetAttr(0.003)
  pcol.CreateRestOffsetAttr(0.0)
  mat_path = "/World/TerrainPhysicsMat"
  if not stage.GetPrimAtPath(mat_path).IsValid():
    mat = UsdShade.Material.Define(stage, mat_path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(friction)
    pmat.CreateDynamicFrictionAttr(friction)
    pmat.CreateRestitutionAttr(0.0)
  UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
    UsdShade.Material(stage.GetPrimAtPath(mat_path)),
    UsdShade.Tokens.weakerThanDescendants,
    "physics",
  )


def load_mesh_triangles(path: Path):
  """Minimal OBJ / binary-STL mesh loader (zero trimesh dependency)."""
  if path.suffix.lower() == ".obj":
    verts = []
    faces = []
    for line in path.read_text(errors="ignore").splitlines():
      if line.startswith("v "):
        p = line.split()
        verts.append((float(p[1]), float(p[2]), float(p[3])))
      elif line.startswith("f "):
        toks = line.split()[1:]
        idx = [int(t.split("/")[0]) - 1 for t in toks]
        for k in range(1, len(idx) - 1):
          faces.append((idx[0], idx[k], idx[k + 1]))
    if not verts or not faces:
      return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)
  data = path.read_bytes()
  if len(data) >= 84:
    n_tri = int.from_bytes(data[80:84], "little")
    if 84 + n_tri * 50 == len(data):
      dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
      arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
      verts = arr["v"].reshape(-1, 3).copy()
      faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
      return verts, faces
  return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)


def _flat_face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
  v0 = verts[faces[:, 0]]
  v1 = verts[faces[:, 1]]
  v2 = verts[faces[:, 2]]
  n = np.cross(v1 - v0, v2 - v0)
  ln = np.linalg.norm(n, axis=1, keepdims=True)
  n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), np.array([0.0, 0.0, 1.0], dtype=np.float32))
  return np.repeat(n.astype(np.float32), 3, axis=0)


def add_mesh_collider(stage, path: str, verts: np.ndarray, faces: np.ndarray, color=(0.45, 0.48, 0.52), friction=0.9):
  from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt
  mesh = UsdGeom.Mesh.Define(stage, path)
  mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
  mesh.CreateDoubleSidedAttr(True)
  mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
  mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
  mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
  mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(_flat_face_normals(verts, faces)))
  mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
  mesh.CreateDisplayColorAttr([Gf.Vec3f(*(float(c) ** 2.2 for c in color))])
  UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
  from pxr import PhysxSchema
  pcol = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
  pcol.CreateContactOffsetAttr(0.001)
  pcol.CreateRestOffsetAttr(0.0)
  mcol = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
  mcol.CreateApproximationAttr("none")
  mat_path = f"/World/TerrainPhysicsMat_{int(round(friction * 100))}"
  if not stage.GetPrimAtPath(mat_path).IsValid():
    mat = UsdShade.Material.Define(stage, mat_path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(friction)
    pmat.CreateDynamicFrictionAttr(friction)
    pmat.CreateRestitutionAttr(0.0)
    # Match MuJoCo's element-wise max(f1, f2) contact friction combine rule
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("max")
  UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
    UsdShade.Material(stage.GetPrimAtPath(mat_path)),
    UsdShade.Tokens.weakerThanDescendants,
    "physics",
  )


def field_solids(field_dir: Path | None):
  """Use the same route geometry as MuJoCo, without importing mujoco or mjlab."""
  if not field_dir:
    from wheelleg.field_layout import practice_solids
    yield from practice_solids()
    return
  man = json.loads((field_dir / "collision_manifest.json").read_text())
  paint = frozenset((411, *range(414, 420), 421, *range(423, 430), 431, 433,
                     437, *range(440, 447), 448, 449, *range(451, 457), 458))
  for row in man["solids"]:
    sid = row["id"]
    if sid in (2, 3) or sid in paint:
      continue
    for fn in row["hulls"]:
      v, f = load_mesh_triangles(field_dir / fn)
      if len(f):
        yield sid, v, f


def add_visual_mesh(stage, path: str, verts: np.ndarray, faces: np.ndarray, color=(0.45, 0.48, 0.52)):
  from pxr import Gf, UsdGeom, Vt
  mesh = UsdGeom.Mesh.Define(stage, path)
  mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
  mesh.CreateDoubleSidedAttr(True)
  mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
  mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
  mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
  mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(_flat_face_normals(verts, faces)))
  mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
  mesh.CreateDisplayColorAttr([Gf.Vec3f(*(float(c) ** 2.2 for c in color))])


def build_rmuc_field(stage, field_dir: Path | None):
  """Build practice or external field geometry and the bundled roads.

  Matches wheelleg/field.py + wheelleg/field_roads.py:
  - Collision layer (invisible): exact V-HACD convex hulls + restored road hulls.
  - Visual layer (render-only): exact smooth CAD visual meshes (incl. paint & roads).
  """
  from pxr import UsdGeom
  UsdGeom.Xform.Define(stage, "/World/RMUC")
  use_external = bool(field_dir and (field_dir / "collision_manifest.json").exists())

  # 1. Collision layer (invisible when external CAD visual meshes are loaded)
  col_buckets = {
    "FieldGray": ([], [], 0, (0.36, 0.39, 0.43)),
    "FieldRed":  ([], [], 0, (0.64, 0.28, 0.26)),
    "FieldBlue": ([], [], 0, (0.24, 0.40, 0.64)),
  }
  hull_count = 0
  for sid, v, f in field_solids(field_dir):
    bname = "FieldGray" if sid == 0 else ("FieldRed" if sid % 2 else "FieldBlue")
    vl, fl, v_off, col = col_buckets[bname]
    vl.append(v)
    fl.append(f + v_off)
    hull_count += 1
    col_buckets[bname] = (vl, fl, v_off + len(v), col)

  roads_npz = REPO_ROOT / "wheelleg/assets/rmuc2027_roads.npz"
  vl, fl, v_off, col = col_buckets["FieldGray"]
  with np.load(roads_npz) as assets:
    for sid in (629, 630):
      verts, faces = assets[f"cv{sid}"], assets[f"cf{sid}"]
      va, fa = assets[f"va{sid}"], assets[f"fa{sid}"]
      for k in range(len(va) - 1):
        v = verts[va[k]:va[k + 1]].astype(np.float32)
        f = faces[fa[k]:fa[k + 1]].astype(np.int32)
        vl.append(v)
        fl.append(f + v_off)
        v_off += len(v)
        hull_count += 1
  col_buckets["FieldGray"] = (vl, fl, v_off, col)

  tot_v = tot_f = 0
  for bname, (vl, fl, _, col) in col_buckets.items():
    if not vl:
      continue
    mv = np.concatenate(vl, axis=0)
    mf = np.concatenate(fl, axis=0)
    tot_v += len(mv)
    tot_f += len(mf)
    cpath = f"/World/RMUC/{bname}"
    add_mesh_collider(stage, cpath, mv, mf, color=col, friction=0.9)
    if use_external:
      UsdGeom.Imageable(stage.GetPrimAtPath(cpath)).MakeInvisible()

  # 2. Clean CAD visual layer (no V-HACD hull stratification or missing seams)
  if use_external:
    man = json.loads((field_dir / "collision_manifest.json").read_text())
    paint = frozenset((411, *range(414, 420), 421, *range(423, 430), 431, 433,
                       437, *range(440, 447), 448, 449, *range(451, 457), 458))
    vis_buckets = {
      "VisGray":      ([], [], 0, (0.30, 0.33, 0.36)),
      "VisRoad":      ([], [], 0, (0.34, 0.36, 0.38)),
      "VisRed":       ([], [], 0, (0.66, 0.30, 0.28)),
      "VisBlue":      ([], [], 0, (0.25, 0.42, 0.66)),
    }
    vis_count = 0
    for row in man["solids"]:
      sid = row["id"]
      if sid in (2, 3):
        continue
      v, f = load_mesh_triangles(field_dir / row["visual"])
      if not len(f):
        continue
      if sid in paint:
        bname = "VisRed" if sid >= 437 else "VisBlue"
      elif sid == 0:
        bname = "VisGray"
      else:
        bname = "VisRed" if sid % 2 else "VisBlue"
      vl, fl, v_off, col = vis_buckets[bname]
      vl.append(v)
      fl.append(f + v_off)
      vis_buckets[bname] = (vl, fl, v_off + len(v), col)
      vis_count += 1
    with np.load(roads_npz) as assets:
      vl, fl, v_off, col = vis_buckets["VisRoad"]
      for sid in (629, 630):
        v = assets[f"v{sid}"].astype(np.float32)
        f = assets[f"f{sid}"].astype(np.int32)
        vl.append(v)
        fl.append(f + v_off)
        v_off += len(v)
        vis_count += 1
      vis_buckets["VisRoad"] = (vl, fl, v_off, col)
    for bname, (vl, fl, _, col) in vis_buckets.items():
      if vl:
        add_visual_mesh(stage, f"/World/RMUC/{bname}", np.concatenate(vl, axis=0), np.concatenate(fl, axis=0), color=col)
    print(f"[RMUC] Loaded {hull_count} collision hulls ({tot_f} tris) + {vis_count} CAD visual meshes into PhysX!", flush=True)
  else:
    print(f"[RMUC] Loaded {hull_count} hulls ({tot_v} verts, {tot_f} tris) into PhysX!", flush=True)


class IsaacWheelLegRunner:
  """Zero-mjlab Isaac Sim 4.5.0 PhysX runner for AMEPolicy."""

  def __init__(self, world, stage, robot_usd: str, robot_xml: str, ckpt_path: str, gui: bool = False):
    import omni.physx
    from isaacsim.core.prims import SingleArticulation
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

    self.world = world
    self.stage = stage
    self.gui = gui
    self.site_info, self.joint_info, self.loops = parse_robot_xml(robot_xml)

    # Configure PhysX TGS solver
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/physicsScene"))
    physx_scene.CreateSolverTypeAttr("TGS")
    physx_scene.CreateEnableGPUDynamicsAttr(False)

    # Sublayer robot USD
    stage.GetRootLayer().subLayerPaths.append(robot_usd)

    # Create wheel/chassis physics material (friction=0.9 matching MuJoCo)
    rmat_path = "/World/RobotPhysicsMat"
    rmat = UsdShade.Material.Define(stage, rmat_path)
    rpmat = UsdPhysics.MaterialAPI.Apply(rmat.GetPrim())
    rpmat.CreateStaticFrictionAttr(0.9)
    rpmat.CreateDynamicFrictionAttr(0.9)
    rpmat.CreateRestitutionAttr(0.0)

    leg_names = {"Left_front_joint", "Left_rear_joint", "Right_front_joint", "Right_rear_joint"}
    whl_names = {"Left_Wheel_joint", "Right_Wheel_joint"}
    keep_col_bodies = {"base_link", "Left_Wheel_link", "Right_Wheel_link", "mid360"}
    deg2rad = math.pi / 180.0
    for p in stage.Traverse():
      path = str(p.GetPath())
      if not (path.startswith("/base_link") or path.startswith("/joints")):
        continue
      tn = p.GetTypeName()
      if "Joint" in tn and tn != "PhysicsFixedJoint":
        jname = p.GetName()
        rj = UsdPhysics.RevoluteJoint(p)
        drv = UsdPhysics.DriveAPI.Apply(p, "angular")
        drv.CreateTypeAttr("force")
        if jname in leg_names:
          # Continuous 360-deg hips with implicit PhysX PD (kp=65, kd=2.0, max=40 Nm)
          # plus light coupled 5-bar armature (0.008) for PhysX TGS loop stability without
          # robbing jump push-off impulse on 42 cm walls.
          rj.GetLowerLimitAttr().Set(-float("inf"))
          rj.GetUpperLimitAttr().Set(float("inf"))
          drv.CreateStiffnessAttr().Set(65.0 * deg2rad)
          drv.CreateDampingAttr().Set(2.0 * deg2rad)
          drv.CreateMaxForceAttr().Set(40.0)
          PhysxSchema.PhysxJointAPI.Apply(p).CreateArmatureAttr().Set(0.008)
        elif jname in whl_names:
          # Implicit velocity drive on wheels (kp=0, kd=1+0.01, max=5 Nm)
          drv.CreateStiffnessAttr().Set(0.0)
          drv.CreateDampingAttr().Set(1.01 * deg2rad)
          drv.CreateMaxForceAttr().Set(5.0)
        elif jname == "gimbal_yaw_joint":
          drv.CreateStiffnessAttr().Set(8.0 * deg2rad)
          drv.CreateDampingAttr().Set(0.55 * deg2rad)
          drv.CreateMaxForceAttr().Set(2.0)
        else:
          # Passive linkage knee joints: shift MuJoCo range by -ref & apply XML damping
          if jname in self.joint_info:
            ref, lim = self.joint_info[jname]
            if lim is not None:
              rj.GetLowerLimitAttr().Set(math.degrees(lim[0] - ref))
              rj.GetUpperLimitAttr().Set(math.degrees(lim[1] - ref))
          kd_pass = 0.05 if "rear_child1" in jname else 0.02
          drv.CreateStiffnessAttr().Set(0.0)
          drv.CreateDampingAttr().Set(kd_pass * deg2rad)
          drv.CreateMaxForceAttr().Set(50.0)
      if p.HasAPI(UsdPhysics.CollisionAPI):
        parts = path.split("/")
        body_n = parts[2] if len(parts) > 2 else ""
        if body_n not in keep_col_bodies:
          UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)
        else:
          pcol = PhysxSchema.PhysxCollisionAPI.Apply(p)
          pcol.CreateContactOffsetAttr(0.003)
          pcol.CreateRestOffsetAttr(0.0)
          UsdShade.MaterialBindingAPI.Apply(p).Bind(rmat, UsdShade.Tokens.weakerThanDescendants, "physics")

    # High-precision PhysX articulation iterations for 4 closed loops
    pa = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath("/base_link"))
    pa.CreateSolverPositionIterationCountAttr(32)
    pa.CreateSolverVelocityIterationCountAttr(8)

    # Add 4 closed-loop SphericalJoints (excludeFromArticulation=True)
    for lname, s1, s2 in self.loops:
      b1, p1 = self.site_info[s1]
      b2, p2 = self.site_info[s2]
      sj = UsdPhysics.SphericalJoint.Define(stage, f"/joints/{lname}")
      sj.CreateBody0Rel().SetTargets([Sdf.Path(f"/base_link/{b1}")])
      sj.CreateBody1Rel().SetTargets([Sdf.Path(f"/base_link/{b2}")])
      sj.CreateLocalPos0Attr().Set(Gf.Vec3f(*p1))
      sj.CreateLocalPos1Attr().Set(Gf.Vec3f(*p2))
      sj.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
      sj.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
      sj.CreateExcludeFromArticulationAttr().Set(True)

    # Enable contact reporting on chassis and wheels
    for bname in ("base_link", "Left_Wheel_link", "Right_Wheel_link", "mid360"):
      bp = stage.GetPrimAtPath(f"/base_link/{bname}")
      if bp.IsValid():
        PhysxSchema.PhysxContactReportAPI.Apply(bp).CreateThresholdAttr(0.0)

    self._wc = [False, False]
    self._body_col = False

    def on_contact(headers, _data):
      from pxr import PhysicsSchemaTools
      for h in headers:
        if int(h.type) == 1:  # CONTACT_LOST
          continue
        a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
        a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        for a in (a0, a1):
          if a == "/base_link/Left_Wheel_link":
            self._wc[0] = True
          elif a == "/base_link/Right_Wheel_link":
            self._wc[1] = True
          elif a in ("/base_link/base_link", "/base_link/mid360"):
            self._body_col = True

    self._contact_sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    self._sq = omni.physx.get_physx_scene_query_interface()
    self._xform_cache = UsdGeom.XformCache()

    self.art = SingleArticulation(prim_path="/base_link", name="wheelleg")
    world.scene.add(self.art)
    world.reset()

    self.dof_names = list(self.art.dof_names)
    self.leg_idx = [self.dof_names.index(n) for n in ("Left_front_joint", "Left_rear_joint", "Right_front_joint", "Right_rear_joint")]
    self.whl_idx = [self.dof_names.index(n) for n in ("Left_Wheel_joint", "Right_Wheel_joint")]
    self.gim_idx = self.dof_names.index("gimbal_yaw_joint")

    # Load AMEPolicy policy directly in PyTorch
    from wheelleg.ame import AMEPolicy
    self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=self.dev, weights_only=True)
    self.net = AMEPolicy().to(self.dev)
    self.net.load_state_dict(ck["actor"])
    self.net.eval()

    # Mid-360 ray pool
    self.mid_pool = np.load(REPO_ROOT / "wheelleg/assets/mid360_pool.npy").astype(np.float64)
    self.rng = np.random.default_rng(42)

    # Ring buffer & state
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

  def reset_pose(self, pos, yaw_rad: float = 0.0, tilt_quat_wxyz=None):
    self.reset_buffers()
    # Reset PhysX solver / articulation warm-start state cleanly between episodes
    self.world.reset()
    q_yaw = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)
    q = _quat_mul(q_yaw, tilt_quat_wxyz) if tilt_quat_wxyz is not None else q_yaw
    self.art.set_world_pose(position=np.asarray(pos, dtype=np.float32), orientation=q.astype(np.float32))
    self.art.set_linear_velocity(np.zeros(3, dtype=np.float32))
    self.art.set_angular_velocity(np.zeros(3, dtype=np.float32))
    z = np.zeros(len(self.dof_names), dtype=np.float32)
    self.art.set_joint_positions(z)
    self.art.set_joint_velocities(z)
    self.phi_g = _wrap(yaw_rad)
    self.prev_phi_g = self.phi_g
    self._wc = [False, False]
    self._body_col = False

  def check_loop_errors_mm(self) -> list[float]:
    from pxr import Gf
    self._xform_cache.Clear()
    errs = []
    for _, s1, s2 in self.loops:
      b1, p1 = self.site_info[s1]
      b2, p2 = self.site_info[s2]
      m1 = self._xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(f"/base_link/{b1}"))
      m2 = self._xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(f"/base_link/{b2}"))
      errs.append((m1.Transform(Gf.Vec3d(*p1)) - m2.Transform(Gf.Vec3d(*p2))).GetLength() * 1000.0)
    return errs

  def _cast_terrain_ray(self, origin, direction, max_dist: float) -> float:
    hit = self._sq.raycast_closest(origin, direction, max_dist)
    if not hit.get("hit"):
      return -1.0
    col = hit.get("collision", "")
    if not col.startswith("/base_link/"):
      d = float(hit["distance"])
      return d if 1e-4 < d < max_dist else -1.0
    # Closest hit was on robot itself: use raycast_all to find closest terrain hit
    best = [max_dist + 1.0]

    def _cb(h):
      if not h.collision.startswith("/base_link/") and 1e-4 < h.distance < best[0]:
        best[0] = h.distance
      return True

    self._sq.raycast_all(origin, direction, max_dist, _cb)
    return best[0] if best[0] < max_dist else -1.0

  def _wheel_world_z(self) -> tuple[float, float]:
    self._xform_cache.Clear()
    zl = self._xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath("/base_link/Left_Wheel_link")).ExtractTranslation()[2]
    zr = self._xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath("/base_link/Right_Wheel_link")).ExtractTranslation()[2]
    return float(zl), float(zr)

  def step(self, raw_v: float = 0.0, target_phi: float | None = None, spin_btn: bool = False, use_policy: bool = True):
    dt = 0.02
    pos, quat = self.art.get_world_pose()
    pos = np.asarray(pos, dtype=np.float64)
    R_wb = _quat_to_mat3(np.asarray(quat, dtype=np.float64))
    heading = math.atan2(R_wb[1, 0], R_wb[0, 0])
    grav_b = np.array([-R_wb[2, 0], -R_wb[2, 1], -R_wb[2, 2]], dtype=np.float64)
    up = float(-grav_b[2])

    lin_vel_w = np.asarray(self.art.get_linear_velocity(), dtype=np.float64)
    ang_vel_w = np.asarray(self.art.get_angular_velocity(), dtype=np.float64)
    lin_vel_b = R_wb.T @ lin_vel_w
    ang_vel_b = R_wb.T @ ang_vel_w

    zl, zr = self._wheel_world_z()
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

    # -------- Perception: Mid-360 + ToF via PhysX raycasts --------
    q_all = np.asarray(self.art.get_joint_positions(), dtype=np.float64)
    dq_all = np.asarray(self.art.get_joint_velocities(), dtype=np.float64)
    q_gim = float(q_all[self.gim_idx])
    cg, sg = math.cos(q_gim), math.sin(q_gim)
    R_gim = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_mid = R_wb @ R_gim @ R_MID360_LOCAL
    p_mid = pos + R_wb @ (P_GIMBAL_LOCAL + R_gim @ P_MID360_LOCAL)
    p_tof = pos + R_wb @ P_TOF_LOCAL

    idx_pool = self.rng.integers(0, len(self.mid_pool), size=self.N_MID)
    mid_dirs_w = self.mid_pool[idx_pool] @ R_mid.T
    s = self.slot
    p_mid_t = (float(p_mid[0]), float(p_mid[1]), float(p_mid[2]))
    for i in range(self.N_MID):
      d = mid_dirs_w[i]
      dist = self._cast_terrain_ray(p_mid_t, (float(d[0]), float(d[1]), float(d[2])), 8.0)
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
        # Exact negative-obstacle ray carving from wheelleg/perception.py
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
    p_tof_t = (float(p_tof[0]), float(p_tof[1]), float(p_tof[2]))
    for z in range(self.N_TOF):
      d = tof_dirs_w[z]
      dist = self._cast_terrain_ray(p_tof_t, (float(d[0]), float(d[1]), float(d[2])), 3.5)
      best_d = dist if dist > 0.0 else 3.5
      tof_obs[z] = _clamp(best_d / 3.5, 0.0, 1.0)
      if store_tof and 0.02 <= best_d < 3.49:
        self.pts_buf[s, self.N_MID + z] = p_tof + d * best_d
        self.val_buf[s, self.N_MID + z] = True
      else:
        self.val_buf[s, self.N_MID + z] = False

    self.slot = (self.slot + 1) % self.K_BUF
    self.step_i += 1

    # Build delayed 9x25x3 local elevation map (latency = 3 steps)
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
    q_leg = q_all[self.leg_idx]
    dq_leg = dq_all[self.leg_idx]
    dq_whl = dq_all[self.whl_idx]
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
        hist_v[:, :, 0] = extra[30] * 3.6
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

    # -------- 8 PhysX Substeps (400 Hz) with Implicit DriveAPI PD --------
    from isaacsim.core.utils.types import ArticulationAction
    hip_scale = math.pi / 1.5
    w_tgt_l = float(self.last_act[4]) * 48.0
    w_tgt_r = -float(self.last_act[5]) * 48.0
    sphi, cphi = math.sin(self.phi_g), math.cos(self.phi_g)

    self._wc = [False, False]
    self._body_col = False
    for sub in range(8):
      q = np.asarray(self.art.get_joint_positions(), dtype=np.float64)
      q_tgt = np.zeros(len(self.dof_names), dtype=np.float32)
      v_tgt = np.zeros(len(self.dof_names), dtype=np.float32)
      if use_policy:
        for i, idx in enumerate(self.leg_idx):
          q_tgt[idx] = float(q[idx] + _wrap(float(self.last_act[i]) * hip_scale - q[idx]))
        v_tgt[self.whl_idx[0]] = w_tgt_l
        v_tgt[self.whl_idx[1]] = w_tgt_r

        _, q_sub = self.art.get_world_pose()
        Rm = _quat_to_mat3(np.asarray(q_sub, dtype=np.float64))
        wb = Rm.T @ np.asarray(self.art.get_angular_velocity(), dtype=np.float64)
        sx = -Rm[0, 0] * sphi + Rm[1, 0] * cphi
        sy_g = -Rm[0, 1] * sphi + Rm[1, 1] * cphi
        sz = -Rm[0, 2] * sphi + Rm[1, 2] * cphi
        rate = _clamp(-wb[2] + sz * (sx * wb[0] + sy_g * wb[1]) / max(sx * sx + sy_g * sy_g, 0.16), -8.0, 8.0)
        gain = _clamp((Rm[2, 2] - 0.37) / 0.25, 0.0, 1.0)
        g_err = _wrap(math.atan2(-sx, sy_g) - q[self.gim_idx])
        q_tgt[self.gim_idx] = float(q[self.gim_idx] + gain * _clamp(g_err + (dt * 0.5 + 0.006) * rate, -0.85, 0.85))
        v_tgt[self.gim_idx] = float(gain * rate)
        self.art.apply_action(ArticulationAction(joint_positions=q_tgt, joint_velocities=v_tgt))
      else:
        # Zero-torque free-fall for self-righting initialization
        self.art.apply_action(ArticulationAction(joint_positions=q.astype(np.float32), joint_velocities=v_tgt))
      self.world.step(render=False)

    # Record 6-D actuator torque [LF, LR, RF, RR, WL, WR] (N*m) matching DriveAPI PD gains
    q_end = np.asarray(self.art.get_joint_positions(), dtype=np.float64)
    dq_end = np.asarray(self.art.get_joint_velocities(), dtype=np.float64)
    tau6 = np.zeros(6, dtype=np.float32)
    if use_policy:
      for i, idx in enumerate(self.leg_idx):
        tau6[i] = _clamp(65.0 * _wrap(float(self.last_act[i]) * hip_scale - q_end[idx]) - 2.0 * dq_end[idx], -40.0, 40.0)
      tau6[4] = _clamp(1.0 * (w_tgt_l - dq_end[self.whl_idx[0]]), -5.0, 5.0)
      tau6[5] = _clamp(1.0 * (w_tgt_r - dq_end[self.whl_idx[1]]), -5.0, 5.0)
    self.last_tau = tau6

    if self.gui:
      try:
        from isaacsim.core.utils.viewports import set_camera_view
        p_now, _ = self.art.get_world_pose()
        p_now = np.asarray(p_now, dtype=np.float64)
        c_h, s_h = math.cos(self.phi_g), math.sin(self.phi_g)
        eye = [float(p_now[0] - 3.0 * c_h), float(p_now[1] - 3.0 * s_h), float(p_now[2] + 1.35)]
        tgt = [float(p_now[0] + 0.4 * c_h), float(p_now[1] + 0.4 * s_h), float(p_now[2] + 0.15)]
        set_camera_view(eye=eye, target=tgt)
      except Exception:
        pass
      self.world.render()

    return dict(
      pos=pos, up=up, heading=heading,
      vx=float(lin_vel_b[0]), wz=wz_now,
      roll_deg=abs(math.degrees(math.asin(_clamp(float(grav_b[1]), -1.0, 1.0)))),
      wc=wc, body=body_col, h=h_clear,
      handover=self.handover.active,
    )


def run_motion_suite(sim: IsaacWheelLegRunner, stage):
  print("\n================ ISAAC SIM 4.5 (PhysX) CORE SIM2SIM ================", flush=True)
  # Build test obstacles far apart on the flat plane:
  # 1) 20 cm step platform at x in [4.0, 10.0], y in [4.0, 8.0]
  add_box_collider(stage, "/World/Step20cm", pos=(7.0, 6.0, 0.10), size=(6.0, 4.0, 0.20), color=(0.55, 0.35, 0.32))
  # 2) 15 deg sustained side-slope (camber) lane at x in [0.0, 16.0], y in [-10.0, -6.0]
  #    tilted 15 deg around X axis (roll): quat = [cos(a/2), sin(a/2), 0, 0]
  a15 = math.radians(15.0)
  q15 = (math.cos(0.5 * a15), math.sin(0.5 * a15), 0.0, 0.0)
  add_box_collider(stage, "/World/Camber15deg", pos=(8.0, -8.0, 0.55), size=(16.0, 4.0, 0.10), quat_wxyz=q15, color=(0.35, 0.50, 0.65))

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
  for k in range(175):  # 3.5 s reverse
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
  for _ in range(120):  # 2.4 s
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
  for _ in range(200):  # 4.0 s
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
  sim.reset_pose((2.0, -8.0, 0.94), yaw_rad=0.0)
  for _ in range(45):
    sim.step(0.0, 0.0)
  c_rolls, c_vx, c_min_up = [], [], 1.0
  for k in range(180):  # 3.6 s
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
    # Let robot fall for 0.6 s with zero torque
    for _ in range(30):
      sim.step(0.0, 0.0, use_policy=False)
    start_xy = sim.art.get_world_pose()[0][:2].copy()
    ok_t = None
    upright_s = 0.0
    for k in range(250):  # 5.0 s
      st = sim.step(0.0, None, use_policy=True)
      if st["up"] > 0.90 and not st["body"] and st["h"] > 0.14:
        upright_s += 0.02
      else:
        upright_s = 0.0
      if upright_s >= 0.50 and ok_t is None:
        ok_t = (k + 1) * 0.02
        break
    disp = float(np.linalg.norm(sim.art.get_world_pose()[0][:2] - start_xy))
    if ok_t is not None:
      won_cnt += 1
    print(
      f"[6. Self-Right {name:10s}] righted={ok_t is not None}, t={ok_t if ok_t else 5.0:.2f} s, "
      f"disp={disp:.2f} m, end_up={st['up']:.2f}, handover_active={st['handover']}",
      flush=True,
    )
  print(f"[6. Self-Right Summary] {won_cnt}/{len(poses)} poses righted in Isaac Sim PhysX!", flush=True)


def setup_gui_lighting(stage):
  from pxr import Gf, UsdLux
  dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
  dome.CreateIntensityAttr(1200.0)
  dome.CreateColorAttr(Gf.Vec3f(0.90, 0.94, 1.0))
  sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
  sun.CreateIntensityAttr(2500.0)
  sun.CreateAngleAttr(2.0)


def run_rmuc_suite(sim: IsaacWheelLegRunner, stage, field_dir: Path | None, app=None, loop: bool = False):
  print("Isaac Sim • RMUC2027", field_dir or "bundled practice field", flush=True)
  build_rmuc_field(stage, field_dir)
  # Reset physics once after adding RMUC mesh
  sim.world.reset()

  trials = [
    ("Road Wall (low)",    (-9.78, -1.80, 0.28),  -89.0,  3.6, 3.0, "y < -4.2"),
    ("Fortress Stairs",    (-6.20,  0.00, 0.35),    0.0,  3.6, 4.0, "x > -2.5"),
    ("Narrow Beam Hurdle", ( 2.15, -7.05, 0.38),  180.0,  3.6, 4.5, "x < -0.5"),
    ("Highland Climb",     (-4.14,  3.79, 0.26),  -40.0,  3.6, 5.5, "dist > 3.5"),
    ("Road Reverse (-2.8)",(-9.78, -2.83, 0.28),  -89.0, -2.8, 3.5, "reverse"),
  ]
  while True:
    for name, pos, yaw_deg, v_cmd, dur_s, goal in trials:
      if app is not None and not app.is_running():
        return
      yaw_r = math.radians(yaw_deg)
      sim.reset_pose(pos, yaw_rad=yaw_r)
      for _ in range(40):  # 0.8 s neutral settle
        if app is not None and not app.is_running():
          return
        sim.step(0.0, yaw_r)
      p0 = sim.art.get_world_pose()[0].copy()
      max_z = float(p0[2])
      min_up = 1.0
      vx_list = []
      n_steps = int(round(dur_s / 0.02))
      for k in range(n_steps):
        if app is not None and not app.is_running():
          return
        st = sim.step(v_cmd, yaw_r)
        max_z = max(max_z, float(st["pos"][2]))
        min_up = min(min_up, st["up"])
        if k >= 25:
          vx_list.append(st["vx"])
      p1 = sim.art.get_world_pose()[0]
      dist = float(np.linalg.norm(p1[:2] - p0[:2]))
      dz = max_z - float(p0[2])
      survived = (st["up"] > 0.70)
      print(
        f"[RMUC {name:20s}] surv={survived} dist={dist:5.2f} m, max_dz=+{dz:.2f} m, "
        f"avg_vx={np.mean(vx_list):+5.2f} m/s, end=({p1[0]:+5.2f},{p1[1]:+5.2f},{p1[2]:+4.2f}), end_up={st['up']:.2f}",
        flush=True,
      )
    if not loop:
      break


def run_interactive_drive(sim: IsaacWheelLegRunner, stage, field_dir: Path | None, app):
  """Interactive keyboard driving inside Isaac Sim 4.5.0 GUI on RMUC2027."""
  import carb.input
  import omni.appwindow

  build_rmuc_field(stage, field_dir)
  sim.world.reset()

  spawns = [
    ("1: Road Wall",       (-9.78, -1.80, 0.28), -89.0),
    ("2: Fortress Stairs", (-6.20,  0.00, 0.35),   0.0),
    ("3: Narrow Beam",     ( 2.15, -7.05, 0.38), 180.0),
    ("4: Central Highland",(-4.14,  3.79, 0.26), -40.0),
  ]
  state = {
    "keys": set(),
    "spin": False,
    "spawn_idx": 0,
    "need_reset": True,
    "cam_wide": False,
  }

  KI = carb.input.KeyboardInput
  ET = carb.input.KeyboardEventType

  def on_key(event, *_args):
    k = event.input
    if event.type == ET.KEY_PRESS:
      state["keys"].add(k)
      if k == KI.V:
        state["spin"] = not state["spin"]
        print(f"[DRIVE] Spin mode -> {state['spin']}", flush=True)
      elif k == KI.R:
        state["need_reset"] = True
      elif k == KI.C:
        state["cam_wide"] = not state["cam_wide"]
      elif k == KI.KEY_1:
        state["spawn_idx"] = 0; state["need_reset"] = True
      elif k == KI.KEY_2:
        state["spawn_idx"] = 1; state["need_reset"] = True
      elif k == KI.KEY_3:
        state["spawn_idx"] = 2; state["need_reset"] = True
      elif k == KI.KEY_4:
        state["spawn_idx"] = 3; state["need_reset"] = True
    elif event.type == ET.KEY_RELEASE:
      state["keys"].discard(k)
    return True

  appwin = omni.appwindow.get_default_app_window()
  kb = appwin.get_keyboard()
  inp = carb.input.acquire_input_interface()
  _sub = inp.subscribe_to_keyboard_events(kb, on_key)

  print(
    "\n================ ISAAC SIM 4.5 INTERACTIVE DRIVE (RMUC2027) ================\n"
    "  W / Up    : Forward (+3.6 m/s)\n"
    "  S / Down  : Reverse (-2.8 m/s)\n"
    "  A / Left  : Turn Left   |  D / Right : Turn Right\n"
    "  V         : Toggle Spin |  R         : Respawn\n"
    "  1 / 2 / 3 / 4 : Switch Spawn (Road / Fortress / Beam / Highland)\n"
    "  C         : Toggle Chase Camera Distance\n"
    "============================================================================",
    flush=True,
  )

  phi_tgt = 0.0
  settle_left = 0
  step_n = 0
  while app.is_running():
    t_frame = time.monotonic()
    if state["need_reset"]:
      state["need_reset"] = False
      state["spin"] = False
      name, pos, yaw_deg = spawns[state["spawn_idx"]]
      phi_tgt = math.radians(yaw_deg)
      sim.reset_pose(pos, yaw_rad=phi_tgt)
      settle_left = 35
      print(f"[DRIVE] Spawned at {name} pos={pos} yaw={yaw_deg:.0f} deg", flush=True)

    ks = state["keys"]
    fwd = (1 if (KI.W in ks or KI.UP in ks) else 0) - (1 if (KI.S in ks or KI.DOWN in ks) else 0)
    turn = (1 if (KI.A in ks or KI.LEFT in ks) else 0) - (1 if (KI.D in ks or KI.RIGHT in ks) else 0)

    if settle_left > 0:
      raw_v = 0.0
      settle_left -= 1
    else:
      if sim.handover.active:
        phi_tgt = sim.phi_g
      else:
        phi_tgt = _wrap(phi_tgt + turn * 2.4 * 0.02)
      raw_v = 3.6 if fwd > 0 else (-2.8 if fwd < 0 else 0.0)

    # Adjust chase camera distance if wide mode toggled
    st = sim.step(raw_v=raw_v, target_phi=phi_tgt, spin_btn=state["spin"] and settle_left == 0)
    if state["cam_wide"]:
      try:
        from isaacsim.core.utils.viewports import set_camera_view
        p_now = st["pos"]
        c_h, s_h = math.cos(sim.phi_g), math.sin(sim.phi_g)
        set_camera_view(
          eye=[float(p_now[0] - 4.8 * c_h), float(p_now[1] - 4.8 * s_h), float(p_now[2] + 2.4)],
          target=[float(p_now[0] + 0.5 * c_h), float(p_now[1] + 0.5 * s_h), float(p_now[2] + 0.2)],
        )
      except Exception:
        pass

    step_n += 1
    if step_n % 50 == 0:
      mode_str = "SELF-RIGHT" if st["handover"] else ("SPIN" if state["spin"] else "DRIVE")
      print(
        f"[DRIVE] {mode_str:10s} pos=({st['pos'][0]:+5.2f},{st['pos'][1]:+5.2f},{st['pos'][2]:+4.2f}) "
        f"vx={st['vx']:+5.2f} m/s roll={st['roll_deg']:4.1f} deg up={st['up']:.2f}",
        flush=True,
      )
    dt_used = time.monotonic() - t_frame
    if dt_used < 0.018:
      time.sleep(0.018 - dt_used)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--suite", choices=["motion", "rmuc", "all"], default="all")
  ap.add_argument("--drive", action="store_true", help="interactive keyboard driving in Isaac Sim GUI on RMUC2027")
  ap.add_argument("--ckpt", default=str(REPO_ROOT / "checkpoints/policy.pt"))
  ap.add_argument("--robot-usd", default=str(REPO_ROOT / "out/isaac/robot.usd"))
  ap.add_argument("--robot-xml", default=str(REPO_ROOT / "out/isaac/robot.xml"))
  ap.add_argument("--field-dir", type=Path, default=os.environ.get("WL_FIELD_DIR") or None,
                  help="Optional external CAD directory. Defaults to the bundled practice field.")
  ap.add_argument("--gui", action="store_true")
  args = ap.parse_args()
  if args.drive:
    args.gui = True
  xml = Path(args.robot_xml).resolve()
  usd = Path(args.robot_usd).resolve()
  if not xml.is_file():
    ap.error("First run python -m scripts.prepare_isaac in the mjlab environment.")
  args.robot_xml, args.robot_usd = str(xml), str(usd)

  from isaacsim import SimulationApp
  app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})

  from pxr import Usd
  # Isaac 4.5 can emit a complete set of layers but fail while authoring
  # defaultPrim. This runner consumes named sublayers and requires the actual
  # articulation and joints, not a default prim. Validate both new and cached files.
  importing = not usd.is_file() or usd.stat().st_mtime_ns < xml.stat().st_mtime_ns
  if importing:
    import omni.kit.commands
    from isaacsim.asset.importer.mjcf import _mjcf
    cfg = _mjcf.ImportConfig()
    cfg.fix_base = False
    cfg.import_inertia_tensor = True
    cfg.make_default_prim = False
    cfg.self_collision = False
    cfg.create_physics_scene = False
    cfg.merge_fixed_joints = False
    cfg.set_import_sites(True)
    usd.parent.mkdir(parents=True, exist_ok=True)
    ok, _ = omni.kit.commands.execute("MJCFCreateAsset", mjcf_path=str(xml),
                                      import_config=cfg, dest_path=str(usd))
  robot_layer = Usd.Stage.Open(str(usd)) if usd.is_file() else None
  required = ["/base_link", "/joints/gimbal_yaw_joint"] + [
    f"/joints/{side}_{joint}_joint" for side in ("Left", "Right")
    for joint in ("front", "rear", "Wheel")
  ]
  if not robot_layer or any(not robot_layer.GetPrimAtPath(name).IsValid() for name in required):
    raise RuntimeError(f"Incomplete USD articulation at {usd}. Regenerate with scripts.prepare_isaac.")
  if importing and not ok:
    print("[IsaacSim] Importer reported an error. Verified the named robot and joint layers.", flush=True)
  del robot_layer

  from isaacsim.core.api import World
  world = World(stage_units_in_meters=1.0, physics_dt=0.0025, rendering_dt=0.02)
  stage = world.stage
  if args.gui:
    setup_gui_lighting(stage)
  if not args.drive and args.suite in ("motion", "all"):
    world.scene.add_default_ground_plane(z_position=0.0, static_friction=0.9, dynamic_friction=0.9, restitution=0.0)

  t0 = time.monotonic()
  sim = IsaacWheelLegRunner(world, stage, args.robot_usd, args.robot_xml, args.ckpt, gui=args.gui)
  print(f"[IsaacSim] Initialized in {time.monotonic() - t0:.1f} s (device={sim.dev})", flush=True)

  if args.drive:
    run_interactive_drive(sim, stage, args.field_dir, app)
  elif args.suite == "motion":
    run_motion_suite(sim, stage)
  elif args.suite == "rmuc":
    run_rmuc_suite(sim, stage, args.field_dir, app=app if args.gui else None, loop=args.gui)
  else:
    run_motion_suite(sim, stage)
    # Remove flat ground plane & motion boxes before loading RMUC field (RMUC floor is at z ~ -0.3..0.0)
    try:
      world.scene.remove_object("default_ground_plane")
    except Exception:
      pass
    for p in ("/World/Step20cm", "/World/Camber15deg"):
      if stage.GetPrimAtPath(p).IsValid():
        stage.RemovePrim(p)
    run_rmuc_suite(sim, stage, args.field_dir, app=app if args.gui else None, loop=args.gui)

  sys.stdout.flush()
  os._exit(0)


if __name__ == "__main__":
  main()
