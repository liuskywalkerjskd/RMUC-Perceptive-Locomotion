"""RMUC2027 field as an mjlab terrain, for interactive driving and failure localisation.

The default practice field combines procedural terrain and the bundled road meshes.
Set WL_FIELD_DIR to the generated directory of a separate CAD conversion to use it
instead. Visual surfaces are visible to range sensors (group 0). Invisible hulls
are for contact and the evaluator (group 3).

World frame: X in [-14, 14] m, Y in [-8, 8] m, Z up; Z = 0 is the highest base solid, the floor is
about -0.3 m. The robot spawns at (x, y) given by FieldTerrainCfg.spawn.

"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import mujoco
import numpy as np

from wheelleg import field_roads
from wheelleg.field_layout import practice_solids

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

FIELD_DIR = os.environ.get("WL_FIELD_DIR") or None
FIELD_X = (-14.0, 14.0)
FIELD_Y = (-8.0, 8.0)


def floor_z(xy: tuple[float, float]) -> float:
  """Support height under (x, y) from the field navigation map (NaN where unknown)."""
  h, known, (ox, oy), res = field_roads.support_grid(FIELD_DIR)
  j = int(np.floor((xy[0] - ox) / res))
  i = int(np.floor((xy[1] - oy) / res))
  if 0 <= i < h.shape[0] and 0 <= j < h.shape[1] and known[i, j]:
    return float(h[i, j])
  return float("nan")


@dataclass(kw_only=True)
class FieldTerrainCfg(SubTerrainCfg):
  spawn: tuple[float, float] = (-10.0, -3.0)
  size: tuple[float, float] = (28.0, 16.0)
  vertical_scale: float = 1.0  # optional training curriculum; official field is 1.0
  perimeter_walls: bool = False  # enclosing arena boundary walls around X=±14m, Y=±8m

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    if FIELD_DIR:
      with open(os.path.join(FIELD_DIR, "collision_manifest.json")) as f:
        man = json.load(f)
      restore_roads = field_roads.applies(man)
      spec.meshdir = FIELD_DIR
    else:
      man = {"solids": []}
      restore_roads = True
    # gradient sky instead of a black background (display only)
    spec.add_texture(name="field_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.55, 0.68, 0.82], rgb2=[0.12, 0.14, 0.18], width=256, height=256)
    geoms = []
    for row in man["solids"]:
      sid = row["id"]
      if restore_roads and sid in field_roads.DUPLICATE_PAINT:
        continue
      vname = f"field_v{sid:04d}"
      spec.add_mesh(name=vname, file=row["visual"])
      red, blue = (0.66, 0.30, 0.28, 1.0), (0.25, 0.42, 0.66, 1.0)
      rgba = (0.30, 0.33, 0.36, 1.0) if sid == 0 else (red if sid % 2 else blue)
      paint = restore_roads and sid in field_roads.PAINT
      if paint:
        rgba = red if sid >= 437 else blue
      g = body.add_geom(name=vname, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=vname, group=1 if paint else 0,
                        contype=0, conaffinity=0, rgba=list(rgba), pos=[-FIELD_X[0], -FIELD_Y[0], 0.0])
      geoms.append(TerrainGeometry(geom=g))
      if paint:
        continue
      for k, fn in enumerate(row["hulls"]):
        cname = f"field_c{sid:04d}_{k:03d}"
        spec.add_mesh(name=cname, file=fn)
        g = body.add_geom(name=cname, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=cname, group=3,
                          contype=1, conaffinity=1, rgba=[0, 0, 0, 0], pos=[-FIELD_X[0], -FIELD_Y[0], 0.0])
        geoms.append(TerrainGeometry(geom=g))
    if not FIELD_DIR:
      offset = np.array([-FIELD_X[0], -FIELD_Y[0], 0.])
      for i, (sid, verts, faces) in enumerate(practice_solids()):
        center = verts.mean(axis=0)
        mesh = f"field_v{1000+i}"
        spec.add_mesh(name=mesh, uservert=(verts-center).ravel(), userface=faces.ravel())
        color = (.30,.33,.36,1.) if sid == 0 else ((.66,.30,.28,1.) if sid % 2 else (.25,.42,.66,1.))
        for group, name in ((0, mesh), (3, f"field_c{sid:04d}_{i:03d}")):
          g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh,
                            pos=center+offset, group=group, contype=int(group == 3),
                            conaffinity=int(group == 3), rgba=color if group == 0 else (0,0,0,0))
          geoms.append(TerrainGeometry(geom=g))
    if restore_roads:
      for geom in field_roads.add_roads(spec, body, np.array([-FIELD_X[0], -FIELD_Y[0], 0.])):
        geoms.append(TerrainGeometry(geom=geom))
    ox, oy = -FIELD_X[0], -FIELD_Y[0]
    if self.perimeter_walls:
      # Enclose the 28 m x 16 m RMUC2027 field (X in [-14, 14], Y in [-8, 8]) with solid perimeter walls
      # so interactive driving never falls off the arena edge.
      thick = 0.20
      half_h = 0.70
      z_c = 0.35  # spans Z in [-0.35, +1.05] m
      hx = 0.5 * (FIELD_X[1] - FIELD_X[0])
      hy = 0.5 * (FIELD_Y[1] - FIELD_Y[0])
      wall_specs = (
        ("north", (0.0 + ox,  hy + 0.5 * thick + oy, z_c), (hx + thick, 0.5 * thick, half_h)),
        ("south", (0.0 + ox, -hy - 0.5 * thick + oy, z_c), (hx + thick, 0.5 * thick, half_h)),
        ("east",  ( hx + 0.5 * thick + ox, 0.0 + oy, z_c), (0.5 * thick, hy, half_h)),
        ("west",  (-hx - 0.5 * thick + ox, 0.0 + oy, z_c), (0.5 * thick, hy, half_h)),
      )
      for wname, wpos, wsize in wall_specs:
        gv = body.add_geom(
          name=f"field_perimeter_v_{wname}", type=mujoco.mjtGeom.mjGEOM_BOX,
          size=list(wsize), pos=list(wpos), group=0, contype=0, conaffinity=0,
          rgba=[0.28, 0.32, 0.38, 0.0],
        )
        gc = body.add_geom(
          name=f"field_c_perimeter_{wname}", type=mujoco.mjtGeom.mjGEOM_BOX,
          size=list(wsize), pos=list(wpos), group=3, contype=1, conaffinity=1,
          rgba=[0.0, 0.0, 0.0, 0.0],
        )
        geoms.append(TerrainGeometry(geom=gv))
        geoms.append(TerrainGeometry(geom=gc))
    if self.vertical_scale != 1.:
      if not 0.<self.vertical_scale<=1.:raise ValueError('Invalid terrain height scale')
      for item in geoms:
        item.geom.pos[2] *= self.vertical_scale
      # A visual surface and its contact proxy can share the same mesh.
      for name in {item.geom.meshname for item in geoms if item.geom.meshname}:
        spec.mesh(name).scale[2] *= self.vertical_scale
    # (the generator adds the tile-corner offset (-14, -8) to every geom position, so each geom is
    # pre-shifted by (+14, +8) above to land at its field coordinates)
    # A single 28 x 16 m tile: the generator centres the grid on the world origin, so the tile corner
    # is (-14, -8) and the field keeps its own coordinates. The spawn origin is relative to that corner.
    return TerrainOutput(origin=np.array([self.spawn[0] + ox, self.spawn[1] + oy, 0.0]), geometries=geoms)


def _initial_field_pose(spec: mujoco.MjSpec):
  """Keep qpos0 clear of the central highland until the first reset.

  mjlab calls mj_forward before uploading to Warp. The robot's default local
  position (0, 0, 0.31) is inside the deck in field coordinates. Park the
  compiled body above an open lane without changing reset poses or keyframes.
  The standalone wall demo replaces the field, so leave its qpos0 untouched.
  """
  if any(g.name.startswith("field_c") for g in spec.geoms):
    spec.body("robot/base_link").pos[:] = (-10., -2., .36)


def field_env_cfg(spawn: tuple[float, float] = (-10.0, -3.0), play: bool = True, edge_speed: float = 2.6, *, perimeter_walls: bool = False):
  """Student env (modes, perception) on the RMUC2027 field. One robot, no curriculum, no pushes."""
  from mjlab.terrains import TerrainEntityCfg
  from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
  from wheelleg import modes as MD
  from wheelleg import student as ST

  cfg = ST.student_env_cfg(play)
  cfg.scene.spec_fn = _initial_field_pose
  gen = TerrainGeneratorCfg(
    size=(28.0, 16.0), border_width=0.0, num_rows=1, num_cols=1, curriculum=True,
    sub_terrains={"rmuc2027": FieldTerrainCfg(spawn=spawn, perimeter_walls=perimeter_walls)}, add_lights=True,
  )
  cfg.scene.terrain = TerrainEntityCfg(terrain_type="generator", terrain_generator=gen, max_init_terrain_level=0)
  cfg.scene.num_envs = 1
  cfg.curriculum = {}
  cfg.events.pop("push_robot", None)
  cfg.events["reset_base"].params["pose_range"].update({"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.05, 0.05), "yaw": (0.0, 0.0)})
  cfg.commands["skill"].assist_prob = (0.0, 0.0)
  cfg.commands["skill"].random_jump_rate = 0.0
  tw = cfg.commands["twist"]
  cfg.commands["twist"] = MD.ModeCommandCfg(
    entity_name=tw.entity_name, resampling_time_range=(1e9, 1e9), rel_standing_envs=0.0,
    rel_heading_envs=0.0, rel_forward_envs=0.0, heading_command=False, ranges=tw.ranges, v_max=3.0, edge_speed=edge_speed)
  cfg.episode_length_s = 3600.0
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations.pop("time_out", None)
  return cfg
