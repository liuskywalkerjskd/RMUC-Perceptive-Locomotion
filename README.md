# RMUC2027 Wheel-Leg Traversal (AME-2)

End-to-end perceptive locomotion control for a wheel-legged robot based on [AME-2](https://arxiv.org/abs/2601.08485), using a single Livox MID-360 LiDAR and a front 8×8 ToF sensor in MuJoCo-Warp (`mjlab`).

![RMUC2027 Wheel-Leg AME-2 Demo](media/demo.gif)

## Live Online Demo

Drive the trained policy directly in your browser (no local setup required):

- **Hugging Face Space**: https://huggingface.co/spaces/liuskywalkerjskd/RM-Drive

## Installation

Tested on Linux with Python 3.11 and an NVIDIA GPU (CUDA):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.11.0 torchvision==0.26.0
python -m pip install -r requirements.txt
```

## Evaluation

```bash
# 96-trial randomized evaluation across 6 RMUC routes
python -m scripts.evaluate --ckpt checkpoints/policy.pt --per-route 16 --out runs/eval_practice.json

# Full AME-2 gate suite (L9 8-track course, 75% cell dropout, RMUC routes, sustained camber)
python -m scripts.eval_ame2_suite --ckpt checkpoints/policy.pt --out runs/eval_suite.json
```

## Local & Remote Interactive Driving

```bash
# Local desktop window (W/S: drive, Mouse/Arrows: gimbal yaw, V: spin, C/Scroll: camera, Tab: perception overlay, R: reset)
python drive_field.py --ckpt checkpoints/policy.pt

# LAN browser remote driving (open http://<HOST_IP>:8765/)
python drive_web.py --port 8765 --ckpt checkpoints/policy.pt
```

> If full RMUC2027 CAD assets exist at `~/rmuc2027_assets/generated`, driving and training scripts load them automatically. Pass `--practice-field` or `unset WL_FIELD_DIR` to use the bundled practice field.

## Training from Scratch

```bash
# Print all stage commands without launching training
bash scripts/train.sh --dry-run runs/ame2

# Short GPU smoke test (Stage 0 -> Stage 1 -> Stage 2 -> Reverse -> Eval)
bash scripts/train.sh --smoke runs/smoke

# Full 3-stage AME-2 training (outputs runs/ame2/policy.pt)
bash scripts/train.sh runs/ame2
```

Individual stages can be run with `--mapper-only`, `--teacher-only`, `--student-only`, or resumed with `--from <task>`.

## ONNX Export & Sim2Sim Verification

```bash
# Export single-step recurrent ONNX model (inputs: prop, pmap, extra, h_in)
python -m scripts.export_onnx --ckpt checkpoints/policy.pt --out runs/policy.onnx

# Optional: Isaac Sim 4.5 (PhysX) zero-shot Sim2Sim (requires ISAACSIM_PATH)
python -m scripts.prepare_isaac
"$ISAACSIM_PATH/python.sh" -u scripts/sim2sim_isaac.py --suite all

# Optional: MotrixSim 1.0 zero-shot Sim2Sim
python scripts/sim2sim_motrix.py --suite rmuc
```
