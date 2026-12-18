#!/usr/bin/env bash
# Official AME-2 (arXiv:2601.08485) 3-stage locomotion & neural-mapping pipeline:
#   Stage 0: Offline kinematic Neural Elevation Mapper (Mid-360 + ToF -> exact 2-layer GT)
#   Stage 1: Privileged Ground-Truth-Map AME-2 Teacher + 16-expert MoE Critic (Multi-Head PPO)
#   Stage 2: Online-Mapping Perceptive AME-2 Student (PPO + Action Distillation + Map Embedding MSE)
# Run from the repository root.
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=".:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
set -u
PY="${PY:-python}"
recovery=checkpoints/self_righting_actor.pt
teacher_ckpt=
mapper_ckpt=
mode=ame2
smoke=()
dry=false
start=
usage() {
  cat <<'HELP'
bash scripts/train.sh [options] [OUT_DIR]
  (default)           run full Official AME-2 3-stage pipeline (Stage 0 -> Stage 1 -> Gate -> Stage 2 -> Reverse -> Gate)
  --mapper-only       run Stage 0 offline kinematic Neural Elevation Mapper training only
  --teacher-only      run Stage 1 privileged ground-truth-map AME-2 Teacher RL + gate eval only
  --student-only      run Stage 2 online-mapping AME-2 Student + reverse head + gate eval (uses --teacher-ckpt / --mapper-ckpt)
  --teacher-ckpt P    Stage 1 Teacher checkpoint for --student-only (default: OUT_DIR/teacher/best.pt)
  --mapper-ckpt P     Stage 0 Mapper checkpoint for --student-only (default: OUT_DIR/mapper_offline/mapper.pt)
  --smoke             short GPU check with real updates, no policy ranking
  --from TASK         start at a task in an existing run, keeping earlier outputs
  --dry-run           print the exact commands without launching training
Set PY for the interpreter, ENVS to cap the per-task environment count.
HELP
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mapper-only) [[ "$mode" == ame2 ]] || { usage >&2; exit 2; }; mode=mapper ;;
    --teacher-only) [[ "$mode" == ame2 ]] || { usage >&2; exit 2; }; mode=teacher ;;
    --student-only) [[ "$mode" == ame2 ]] || { usage >&2; exit 2; }; mode=student ;;
    --teacher-ckpt) teacher_ckpt="${2:?missing teacher checkpoint path}"; shift ;;
    --mapper-ckpt) mapper_ckpt="${2:?missing mapper checkpoint path}"; shift ;;
    --smoke) smoke=(--smoke) ;;
    --from) start="${2:?missing task name}"; shift ;;
    --dry-run) dry=true ;;
    -h|--help) usage; exit ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
  shift
done
if [[ $# -gt 1 || ( ( -n "$teacher_ckpt" || -n "$mapper_ckpt" ) && "$mode" != student ) ]]; then
  usage >&2; exit 2
fi
if (( ${#smoke[@]} )); then
  OUT="${1:-runs/smoke}"
  cap="${ENVS:-12}"
else
  OUT="${1:-runs/$mode}"
  cap="${ENVS:-4096}"
  # Prefer the full photorealistic CAD RMUC2027 field for full training when available
  if [[ -z "${WL_FIELD_DIR:-}" && -f "$HOME/rmuc2027_assets/generated/collision_manifest.json" ]]; then
    export WL_FIELD_DIR="$HOME/rmuc2027_assets/generated"
  fi
fi
[[ "$cap" =~ ^[1-9][0-9]*$ && "$cap" -ge 6 ]] || { echo 'ENVS must be at least 6' >&2; exit 2; }
[[ -n "$OUT" && "$(realpath -m -- "$OUT")" != "$(realpath checkpoints)" ]] || { echo 'Choose a separate output directory' >&2; exit 2; }
if (( ${#smoke[@]} && cap > 12 )); then cap=12; fi
if ! "$dry"; then
  mkdir -p -- "$OUT"
  exec 9>"$OUT/.train.lock"
  flock -n 9 || { echo "Another training process is using $OUT" >&2; exit 1; }
fi
run_task() {
  local task="$1" count="$2" entry="$3"
  shift 3
  if [[ -n "$start" && "$start" != "$task" ]]; then return; fi
  start=
  if (( count > cap )); then count="$cap"; fi
  local cmd=("$PY" -u -m "$entry" --out "$OUT/$task" --envs "$count" "${smoke[@]}" "$@")
  echo "=== $task ==="
  printf '%q ' "${cmd[@]}"; echo
  if ! "$dry"; then "${cmd[@]}"; fi
}
run_eval() {
  local task="$1" entry="$2"
  shift 2
  if [[ -n "$start" && "$start" != "$task" ]]; then return; fi
  start=
  local cmd=("$PY" -u -m "$entry" --out "$OUT/$task/report.json" "${smoke[@]}" "$@")
  echo "=== $task ==="
  printf '%q ' "${cmd[@]}"; echo
  if ! "$dry"; then "${cmd[@]}"; fi
}
finish() {
  if [[ -n "$start" ]]; then echo "Unknown task in this plan: $start" >&2; exit 2; fi
  if ! "$dry"; then
    cp "$1" "$2.tmp"
    mv "$2.tmp" "$2"
  fi
  echo "Output: $2"
}

# ---- Official AME-2 Stage 0: Offline Kinematic Neural Elevation Mapper ----
if [[ "$mode" == ame2 || "$mode" == mapper ]]; then
  run_task mapper_offline 256 scripts.train_mapper_offline \
    --course-batches 48 --field-batches 32 --seq-len 14 --epochs 40 --batch 256 --lr 1.2e-3 --seed 4301
  mapper_ckpt="$OUT/mapper_offline/mapper.pt"
  if [[ "$mode" == mapper ]]; then finish "$mapper_ckpt" "$OUT/mapper.pt"; exit; fi
fi

# ---- Official AME-2 Stage 1: Privileged Ground-Truth-Map Teacher RL (8-track + real RMUC field) ----
if [[ "$mode" == ame2 || "$mode" == teacher ]]; then
  run_task teacher 1536 scripts.train_ame2_teacher \
    --rmuc-envs 512 --iters 2000 --steps 24 --epochs 3 --mini-batches 24 --lr 3e-4 --init-level 0 --seed 117
  teacher_ckpt="$OUT/teacher/best.pt"
  run_eval eval_teacher scripts.eval_ame2_suite --ckpt "$teacher_ckpt" --seed 2027
  if [[ "$mode" == teacher ]]; then finish "$teacher_ckpt" "$OUT/ame2_teacher.pt"; exit; fi
fi

# ---- Official AME-2 Stage 2: Online-Mapping Perceptive Student (8-track + real RMUC field) ----
teacher_ckpt="${teacher_ckpt:-$OUT/teacher/best.pt}"
mapper_ckpt="${mapper_ckpt:-$OUT/mapper_offline/mapper.pt}"
run_task student 160 scripts.train_ame2_student \
  --rmuc-envs 96 --teacher "$teacher_ckpt" --mapper "$mapper_ckpt" --recovery "$recovery" \
  --iters 2000 --warmup-iters 300 --chunks 2 --epochs 4 --batch-chunks 128 \
  --lr 3.5e-4 --ppo-lr 1.2e-4 --seed 4302
# Frozen-backbone reverse branch fine-tuning near obstacles (forward/camber/righting weights stay bit-exact)
run_task reverse 192 scripts.train_reverse \
  --init "$OUT/student/best.pt" --iters 80 --lr 3e-4 --std 0.24 --seed 4902
run_eval eval_student scripts.eval_ame2_suite --ckpt "$OUT/reverse/best.pt" --seed 2027
finish "$OUT/reverse/best.pt" "$OUT/policy.pt"
