"""Export trained AMEPolicy / CNNPolicy checkpoint to a single-file FP32 ONNX model."""
from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch

from wheelleg.ame import AMEPolicy


class PolicyStep(torch.nn.Module):
  def __init__(self, net: torch.nn.Module):
    super().__init__()
    self.net = net

  def forward(self, prop, pmap, extra, h):
    p = prop.clamp(-8.0, 8.0)
    hist = p[:, -18:].reshape(-1, 6, 3)
    v_req = (extra[:, -6:-5] * 3.6).expand(-1, 6).unsqueeze(-1)
    hist_new = torch.cat((v_req, hist[:, :, 1:]), dim=-1).reshape(-1, 18)
    p_new = torch.cat((p[:, :-18], hist_new), dim=1)
    raw = torch.cat((p_new, pmap.nan_to_num().clamp(-10.0, 10.0), extra.nan_to_num().clamp(-10.0, 10.0)), dim=1).unsqueeze(1)
    a, s, h_out = self.net(raw, h)
    return a[:, 0].clamp(-1.5, 1.5), s[:, 0], h_out


def export_onnx(ckpt_path: Path, out_path: Path):
  ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
  if ck.get('arch') != 'ame':
    raise ValueError('Expected an AME-2 policy checkpoint')
  net = AMEPolicy()
  net.load_state_dict(ck['actor'])
  net.eval()

  wrapper = PolicyStep(net).eval()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(
    wrapper,
    (torch.zeros(1, 150), torch.zeros(1, 739), torch.zeros(1, 36), torch.zeros(2, 1, 384)),
    str(out_path),
    input_names=['prop', 'pmap', 'extra', 'h_in'],
    output_names=['action', 'speed', 'h_out'],
    opset_version=17,
    dynamo=False,
  )
  onnx.checker.check_model(onnx.load(str(out_path)))
  print(f'ONNX exported: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)')


def main():
  p = argparse.ArgumentParser(description='Export wheel-leg policy checkpoint to ONNX')
  p.add_argument('--ckpt', type=Path, default=Path('checkpoints/policy.pt'))
  p.add_argument('--out', type=Path, default=Path('out/policy.onnx'))
  a = p.parse_args()
  export_onnx(a.ckpt, a.out)


if __name__ == '__main__':
  main()
