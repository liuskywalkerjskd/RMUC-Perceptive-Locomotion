"""Procedural practice field for the bundled routes, in metres.

No scene files or simulator imports are needed here. Both engines use the
same solid prisms. The detailed road decks, ramps and corrugations are added
separately from rmuc2027_roads.npz. This is not a full CAD replica.
"""
from __future__ import annotations

import numpy as np


# Top, underside, then the four side faces. The first four vertices of a
# slab are its counterclockwise, planar upper face.
_FACES = np.array([
    [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
    [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
    [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
], dtype=np.int32)


def _slab(sid, x0, x1, y0, y1, top, depth, *, side=1, far=None):
  """Create a sloped slab. Optional far=(left, right) tapers it at y1."""
  left, right = far if far is not None else (x0, x1)
  upper = np.array([[x0, y0, 0], [x1, y0, 0], [right, y1, 0], [left, y1, 0]], dtype=float)
  upper[:, 2] = top
  upper[:, :2] *= side
  return sid, np.vstack([upper, upper - (0, 0, depth)]), _FACES


def beam_lane(side=1):
  """Inclined support, open beam and side rails matching CleanBeam's clearance test."""
  def height(y):
    return .0145 + .0262 * (y + 7.05)

  def strip(x0, x1, y0, y1, rise, depth):
    a, b = height(y0) + rise, height(y1) + rise
    return _slab(51 if side == 1 else 52, x0, x1, y0, y1, (a, a, b, b), depth, side=side)

  yield strip(-1.40, 10.9, -7.50, -6.23, 0., .20)
  yield strip(-.19875, .15125, -7.45, -6.31, .27, .025)
  for y in (-7.45, -6.36):
    yield strip(-.19875, .15125, y, y + .05, .245, .245)


def practice_solids():
  """Yield (surface ID, vertices, faces). The route atlas groups by surface ID."""
  for side in (1, -1):
    # 1.5 degree drainage pitch. Both halves share a support ID across y=0.
    # A millimetre of overlap keeps rays on a seam from missing both triangles.
    yield _slab(0, -14., 14., -.001, 8., (-.000974, -.000974, -.2106, -.2106), .10, side=side)

    # Central deck, chamfered approach to the high lip, and the back ramp.
    yield _slab(10, -4.05, 4.05, -.001, 2.001, (.336026, .336026, .28357, .28357), .40, side=side)
    yield _slab(10, -4.05, 4.05, 2., 4.90, (.2836, .2836, .2076, .2076), .40,
                side=side, far=(-2.02, 3.35))
    yield _slab(10, -2.02, 3.35, 4.90, 5.41, (.2076, .2076, .092, .092), .30,
                side=side, far=(-1.66, 2.78))
    yield _slab(11, -4.05, -3.80, 2., 4.90, (.34, .34, .264, .264), .21,
                side=side, far=(-2.02, -1.77))

    # Two separate treads. The edge of the second one is above the deck.
    yield _slab(12, -4.85, -4.07, -1.15, 1.15, (.219, .243, .243, .219), .30, side=side)
    yield _slab(13, -4.08, -3.84, -2., 2., .387, .45, side=side)
    yield _slab(10, -1.88, 1.88, 1.249, 1.89, (.40, .40, .2865, .2865), .20,
                side=side, far=(-1.22, 1.22))
    yield _slab(10, -2., -1.399, -1.25, 1.25, (.337, .40, .40, .337), .20, side=side)

    # Outer perimeter stops a missed turn from falling off the simulation.
    yield _slab(21, -14., 14., 7.92, 8., .24, .50, side=side)
    yield _slab(22, 13.92, 14., -7.92, 7.92, .24, .50, side=side)

  yield _slab(10, -1.4, 1.4, -1.25, 1.25, .40, .20)
  yield _slab(23, -.53, .53, -.53, .53, .75, .35)
  yield from beam_lane()
  yield from beam_lane(-1)


def practice_grid(shape, origin, resolution):
  """Height overlay at cell centres. Sensors and rewards use real simulator rays."""
  x = origin[0] + (np.arange(shape[1]) + .5) * resolution
  y = origin[1] + (np.arange(shape[0])[:, None] + .5) * resolution
  heights = np.full(shape, -np.inf, dtype=np.float32)
  for _, vertices, _ in practice_solids():
    a, b, c, d = vertices[:4]
    u = (y - a[1]) / (d[1] - a[1])
    left = a[0] + u * (d[0] - a[0])
    right = b[0] + u * (c[0] - b[0])
    inside = ((u >= 0.) & (u <= 1.) & (x >= np.minimum(left, right)) & (x <= np.maximum(left, right)))
    z = a[2] + u * (d[2] - a[2]) + (x - left) * (b[2] - a[2]) / (b[0] - a[0])
    np.maximum(heights, z, where=inside, out=heights)
  return heights, np.isfinite(heights)
