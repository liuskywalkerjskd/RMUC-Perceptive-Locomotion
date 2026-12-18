"""Surface-model supplement to the original solids-only RMUC 2027 export."""
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

SOURCE = 'a5ad3ede3b7674fc98f2e73b71717216383cb2b4b5dcdbe900c2038918bea8e0'
ORIGIN = (7.20660500064696e-06, 1.6243436765, -1.640343674941)
# Thin edge paint and ramp markings in the two road assemblies. Keep the CAD
# shapes for appearance; neither contacts nor terrain rangefinders need paint.
PAINT = frozenset((411, *range(414,420), 421, *range(423,430), 431, 433,
                   437, *range(440,447), 448, 449, *range(451,457), 458))
# Byte-for-byte identical vertex coordinates to 421 and 458 respectively.
DUPLICATE_PAINT = (2, 3)
ASSET = Path(__file__).with_name('assets') / 'rmuc2027_roads.npz'


def applies(manifest):
  return (manifest.get('source_sha256') == SOURCE and len(manifest['solids']) == 629
          and np.allclose(manifest['coordinate_transform'], ORIGIN, atol=1e-8, rtol=0))


def add_roads(spec, body, tile_offset):
  """Group 0: original CAD faces. Group 3: convex volumes in the same frame."""
  with np.load(ASSET) as assets:
    for sid in (629, 630):
      def geom(name, vertices, faces, visual):
        # Center before converting to MuJoCo floats (some columns are narrow).
        center = vertices.mean(axis=0, dtype=float)
        spec.add_mesh(name=name, uservert=(vertices-center).ravel(), userface=faces.ravel())
        return body.add_geom(name=name, meshname=name, type=mujoco.mjtGeom.mjGEOM_MESH,
            pos=center+tile_offset, group=0 if visual else 3, contype=int(not visual),
            conaffinity=int(not visual), rgba=(.34,.36,.38,1) if visual else (0,0,0,0))

      yield geom(f'field_v{sid:04d}', assets[f'v{sid}'], assets[f'f{sid}'], True)
      verts, faces = assets[f'cv{sid}'], assets[f'cf{sid}']
      va, fa = assets[f'va{sid}'], assets[f'fa{sid}']
      for k in range(len(va)-1):
        yield geom(f'field_c{sid:04d}_{k:03d}', verts[va[k]:va[k+1]], faces[fa[k]:fa[k+1]], False)


@lru_cache(maxsize=2)
def support_grid(directory):
  """Driving overlay/support samples; do not reinterpret old planner free-space labels."""
  import json
  if directory:
    directory = Path(directory)
    with np.load(directory / 'navmap.npz') as nav:
      height, known, origin, res = nav['height'], nav['known'], nav['origin'], float(nav['resolution'])
    with (directory / 'collision_manifest.json').open() as f:
      use_roads = applies(json.load(f))
  else:
    from wheelleg.field_layout import practice_grid
    with np.load(ASSET) as roads:
      origin, res = roads['origin'], float(roads['resolution'])
      height, known = practice_grid(tuple(roads['shape']), origin, res)
    use_roads = True
  if use_roads:
    with np.load(ASSET) as roads:
      if (height.shape != tuple(roads['shape']) or not np.allclose(origin, roads['origin'])
          or not np.isclose(res, roads['resolution'])):
        raise ValueError('Road height samples do not match this navigation grid')
      ix, h = roads['grid_index'], roads['grid_z']
      height.flat[ix] = np.where(known.flat[ix], np.maximum(height.flat[ix], h), h)
      known.flat[ix] = True
  return height, known, origin, res
