"""Ledge terrain: a raised platform with a vertical edge; the robot starts on top and drives off.

The platform is centred in the tile, so any heading reaches an edge; the ground around it is the
tile floor (z = 0). Difficulty scales the drop height linearly over drop_range. The RMUC2027 field
has such edges (raised bases and platforms, 0.25-0.45 m above the floor).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class LedgeTerrainCfg(SubTerrainCfg):
  drop_range: tuple[float, float] = (0.10, 0.55)
  platform_size: float = 4.0
  climb: bool = False        # start on the floor in front of the platform (step-up test) instead of on top

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = self.size
    cx, cy = sx / 2, sy / 2
    drop = self.drop_range[0] + difficulty * (self.drop_range[1] - self.drop_range[0])
    box = mujoco.mjtGeom.mjGEOM_BOX
    floor = body.add_geom(type=box, size=(sx / 2, sy / 2, 0.05), pos=(cx, cy, -0.05))
    half = self.platform_size / 2
    plat = body.add_geom(type=box, size=(half, half, drop / 2), pos=(cx, cy, drop / 2))
    origin = np.array([cx - half - 1.5, cy, 0.0]) if self.climb else np.array([cx, cy, drop])
    return TerrainOutput(
      origin=origin,
      geometries=[TerrainGeometry(geom=floor, color=(0.45, 0.42, 0.38, 1.0)),
                  TerrainGeometry(geom=plat, color=(0.35, 0.40, 0.52, 1.0))],
    )


@dataclass(kw_only=True)
class WallRingTerrainCfg(SubTerrainCfg):
  """Concentric square walls on flat ground; the robot starts in the middle and meets a wall in any
  heading. Wall height scales with difficulty; the wall is thin (like the field's low barriers)."""
  height_range: tuple[float, float] = (0.12, 0.40)
  thickness: float = 0.30
  first_half: float = 1.6
  spacing: float = 1.7

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = self.size
    cx, cy = sx / 2, sy / 2
    h = self.height_range[0] + difficulty * (self.height_range[1] - self.height_range[0])
    box = mujoco.mjtGeom.mjGEOM_BOX
    geoms = [body.add_geom(type=box, size=(sx / 2, sy / 2, 0.05), pos=(cx, cy, -0.05))]
    half = self.first_half
    lim = min(sx, sy) / 2 - 0.3
    t = self.thickness / 2
    while half + self.thickness < lim:
      for dx, dy, hx, hy in ((0, half, half + self.thickness, t), (0, -half, half + self.thickness, t),
                             (half, 0, t, half), (-half, 0, t, half)):
        geoms.append(body.add_geom(type=box, size=(hx, hy, h / 2), pos=(cx + dx, cy + dy, h / 2)))
      half += self.spacing
    return TerrainOutput(
      origin=np.array([cx, cy, 0.0]),
      geometries=[TerrainGeometry(geom=g, color=(0.45, 0.42, 0.38, 1.0)) for g in geoms],
    )
