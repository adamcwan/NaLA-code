#!/usr/bin/env bash
# Launch mixed_all training with DeepSpeed (8 GPUs).
# Set CUDA_VISIBLE_DEVICES before running if needed.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export NALA_ROOT="$ROOT"
export NALA_DATA_ROOT="${NALA_DATA_ROOT:-$ROOT/data}"

resume_from="${NALA_RESUME_FROM:-}"
output_dir="${NALA_OUTPUT_DIR:-$ROOT/outputs/ckpt/mixed_all}"
log_dir="$output_dir"
to_log="${NALA_TRAIN_LOG:-$output_dir/train.log}"

lr=1e-5
encoder_lr=0
stage=2
epochs=100
dataset_to_use=mixed_all
mem_epoch_and_opt_state=false
num_workers=8
batch_size=4
save_epochs=5
max_length=4096
max_assets_per_seq=20
grad_acc_steps=4
asset_encoder_type=pointmae
lora_r=64
lora_alpha=128
presume_gt_rate=0.0
master_port=29500

mkdir -p "$output_dir"
extra_resume=()
if [[ -n "$resume_from" ]]; then
  extra_resume=(--resume_from "$resume_from")
fi

deepspeed --num_gpus="${NALA_NUM_GPUS:-8}" --master_port "$master_port" \
  scripts/train_ds.py \
  --lr "$lr" --encoder_lr "$encoder_lr" --stage "$stage" --epochs "$epochs" \
  --output_dir "$output_dir" --dataset_to_use "$dataset_to_use" \
  --mem_epoch_and_opt_state "$mem_epoch_and_opt_state" --log_dir "$log_dir" \
  --num_workers "$num_workers" --batch_size "$batch_size" --save_epochs "$save_epochs" \
  --max_length "$max_length" --max_assets_per_seq "$max_assets_per_seq" \
  --grad_acc_steps "$grad_acc_steps" --asset_encoder_type "$asset_encoder_type" \
  --lora_r "$lora_r" --lora_alpha "$lora_alpha" --presume_gt_rate "$presume_gt_rate" \
  --data_root "$NALA_DATA_ROOT" \
  "${extra_resume[@]}" \
  > "$to_log" 2>&1 &

echo "Training started. Log: $to_log"
