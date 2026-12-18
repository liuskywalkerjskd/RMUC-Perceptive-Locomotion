"""Seeded six-route evaluation using the released actor, without teacher labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tasks.field_arena import Arena, ROUTES, jitter, write
from wheelleg.field import FIELD_DIR


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--ckpt', type=Path, default=Path('checkpoints/policy.pt'))
  parser.add_argument('--per-route', type=int, default=8)
  parser.add_argument('--seed', type=int, default=2027)
  parser.add_argument('--out', type=Path, default=Path('runs/evaluation.json'))
  args = parser.parse_args()
  if args.per_route < 1:
    parser.error('--per-route must be positive')
  if args.out.suffix != '.json':
    parser.error('--out must be a JSON filename')
  routes = np.tile(np.arange(len(ROUTES)), args.per_route)
  offsets = jitter(np.random.default_rng(args.seed), len(routes))
  arena = Arena(args.ckpt, len(routes), args.seed, manual=True)
  try:
    with torch.inference_mode():
      arena.low.reset()
      rec = arena.run(routes, offsets, args.seed)
  finally:
    arena.w.close()

  rows = {}
  for i, route in enumerate(ROUTES):
    take = routes == i
    passed = int(rec['success'][take].sum())
    failed = int(rec['failed'][take].sum())
    rows[route.name] = dict(passed=passed, failed=failed,
                            timeout=args.per_route - passed - failed)
  summary = dict(checkpoint=args.ckpt.name, sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
                 field='custom' if FIELD_DIR else 'practice', seed=args.seed,
                 per_route=args.per_route, command_mps=3.6, routes=rows,
                 passed=int(rec['success'].sum()), total=len(routes))
  args.out.parent.mkdir(parents=True, exist_ok=True)
  write(args.out, summary)
  print(json.dumps(summary, indent=2))


if __name__ == '__main__':
  main()
