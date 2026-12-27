#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
umask 077

here=$(cd -- "$(dirname -- "$0")" && pwd -P)
checkout=$(cd "$here/../.." && pwd -P)
test -n "${VERL_TRAIN_ROOT:?Set VERL_TRAIN_ROOT to the unmodified two-rank VERL project}"
test -n "${MEDGEMMA_MODEL:?Set MEDGEMMA_MODEL to the original model directory}"
test -n "${FLAGOS_ENV_SCRIPT:?Set FLAGOS_ENV_SCRIPT to the R9 activate.sh path}"
root=$(realpath -e -- "$VERL_TRAIN_ROOT")
model=$(realpath -e -- "$MEDGEMMA_MODEL")
activation=$(realpath -e -- "$FLAGOS_ENV_SCRIPT")
steps="${RUN_STEPS:-300}"
run="${1:?Pass a new absolute output directory}"
devices="${DCU_DEVICES:-${ROCR_VISIBLE_DEVICES:-}}"
if ! [[ "$devices" =~ ^[0-9]+,[0-9]+$ && "${devices%,*}" != "${devices#*,}" ]]; then
    echo "Set DCU_DEVICES to two distinct allocated devices" >&2
    exit 2
fi
if [[ -n "${SLURM_JOB_ID:-}" && -n "${ROCR_VISIBLE_DEVICES:-}" ]]; then
    for device in "${devices%,*}" "${devices#*,}"; do
        [[ ",$ROCR_VISIBLE_DEVICES," == *",$device,"* ]] || { echo "Device outside allocation: $device" >&2; exit 2; }
    done
fi
if ! [[ "$run" == /* && "$steps" =~ ^[1-9][0-9]*$ && "$steps" -le 300 ]]; then
    echo "Use an absolute output path and 1 to 300 steps" >&2
    exit 2
fi
test -f "$root/data/manifests/ready"
test -d "$root/deps"
test -d "$root/data/images"
test -f "$model/config.json"
mkdir -p "$(dirname -- "$run")"
mkdir -- "$run"
cd -- "$run"
run=$PWD
mkdir -p "$run/cache/tmp"
export TMPDIR="$run/cache/tmp"
exec > >(tee "$run/train.log") 2>&1

unset PYTHONPATH FLAGOS_BACKEND_CONFIG FLAGOS_FORCE_BACKEND FLAGOS_DISABLE_FLAGGEMS_PY
for override in "${!FLAGOS_OP_@}"; do unset "$override"; done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
set --
source "$activation"
export PYTHONPATH="$checkout/src:${PYTHONPATH:+$PYTHONPATH:}$run/source:$root/deps"
export FLAGGEMS_HYGON_BF16_TABLES="$run/cache/tables"
export FLAGOS_OP_mean__dim=flaggems
export FLAGOS_OP_native_layer_norm_backward=flaggems
export FLAGOS_OP_convolution=flaggems
export ROCR_VISIBLE_DEVICES="$devices"
export MEDGEMMA_KEEP_TEXT=34 MEDGEMMA_KEEP_VISION=15
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES RAY_ADDRESS FSDP_NO_SHARD CHECK_ROTARY_BUFFERS
export HSA_FORCE_FINE_GRAIN_PCIE=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VERL_PLATFORM=flagos VERL_FP32_MODEL=0 VERL_FP32_LOSS=1 VERL_NUMERIC_HARDENING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$run/cache/triton" XDG_CACHE_HOME="$run/cache/xdg"
export HF_HOME="$run/cache/huggingface" FLAGGEMS_CACHE_DIR="$run/cache/flaggems"
export SKIP_FINAL_SAVE="${SKIP_FINAL_SAVE:-1}"

manifest="$root/data/manifests"
cd "$run"
python -B "$here/prepare_run.py" "$root" "$model" "$run/source" "$FLAGGEMS_HYGON_BF16_TABLES"
printf 'TRAIN_START host=%s devices=%s steps=%s date=%s\n' "$(hostname)" "$ROCR_VISIBLE_DEVICES" "$steps" "$(date -Is)"
printf 'FLAGOS_CONFIG release=%s backend_config=%s\n' "$FLAGOS_RELEASE_ROOT" "${FLAGOS_BACKEND_CONFIG:-default}"
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 "$here/bootstrap.py" \
  "model.partial_pretrain=$model" \
  model.strategy=fsdp model.fsdp_config.model_dtype=bf16 \
  +model.attn_implementation=eager +model.local_files_only=true \
  model.trust_remote_code=false model.use_liger=false \
  model.enable_gradient_checkpointing=true model.lora_rank=0 model.lora_alpha=16 \
  model.fsdp_config.cpu_offload=false model.fsdp_config.offload_params=false \
  "data.train_files=$manifest/train.parquet" "data.val_files=$manifest/validation.parquet" \
  "data.custom_cls.path=$run/source/verl/utils/dataset/nct_multimodal_sft_dataset.py" \
  data.custom_cls.name=NCTMultimodalSFTDataset \
  "+data.data_root=$root/data/images" "+data.model_path=$model" \
  data.train_batch_size=16 data.micro_batch_size_per_gpu=1 \
  data.max_length=512 data.truncation=error +data.num_workers=0 +data.pin_memory=false \
  data.train_max_samples=-1 data.val_max_samples=16 \
  use_remove_padding=false ulysses_sequence_parallel_size=1 \
  optim.lr=1e-5 optim.lr_warmup_steps_ratio=0.03 optim.clip_grad=0.3 optim.weight_decay=0.0 \
  'optim.betas=[0.9,0.999]' 'optim.override_optimizer_config={foreach:false,fused:false}' \
  trainer.device=flagos trainer.nnodes=1 trainer.n_gpus_per_node=2 \
  trainer.seed=42 trainer.total_epochs=2 "trainer.total_training_steps=$steps" \
  trainer.logger='[console]' trainer.project_name=verl-medgemma-nct \
  trainer.experiment_name=bw1000-bf16-default-routing-2gpu \
  "trainer.default_local_dir=$run" trainer.resume_mode=disable trainer.save_freq=-1 trainer.test_freq=-1
