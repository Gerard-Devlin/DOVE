#!/usr/bin/env bash
set -euo pipefail

# Qwen3-VL evaluation for the released DOVE configuration.
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$PWD:$PWD/lmms-eval:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DECORD_EOF_RETRY_MAX="${DECORD_EOF_RETRY_MAX:-20480}"
export LMMS_EVAL_SERIALIZE_DATASET_LOAD="${LMMS_EVAL_SERIALIZE_DATASET_LOAD:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE="${ACCELERATE:-accelerate}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-18891}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

PRETRAINED="${PRETRAINED:-Qwen/Qwen3-VL-8B-Instruct}"
METHODS="${METHODS:-dove}"
RATES="${RATES:-0.01}"
TASKS="${TASKS:-videomme,egoschema_subset,egoschema,longvideobench_val_v,mvbench}"
OUTPUT_PATH="${OUTPUT_PATH:-./logs/lmms_eval/qwen3_vl_dove}"
LIMIT="${LIMIT:-}"
LOG_SAMPLES="${LOG_SAMPLES:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GEN_KWARGS="${GEN_KWARGS:-}"
VERBOSITY="${VERBOSITY:-INFO}"

MAX_NUM_FRAMES="${MAX_NUM_FRAMES:-32}"
MIN_PIXELS="${MIN_PIXELS:-200704}"
MAX_PIXELS="${MAX_PIXELS:-786432}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
EXPANSION="${EXPANSION:-1.25}"
PRUNING_LAYER="${PRUNING_LAYER:-28}"
LLM_RETENTION_RATIO="${LLM_RETENTION_RATIO:-0.1}"

split_csv() { printf '%s' "$1" | tr ',' ' '; }

resolve_launcher() {
  if command -v "$ACCELERATE" >/dev/null 2>&1; then
    LAUNCHER=("$ACCELERATE" launch)
  else
    LAUNCHER=("$PYTHON_BIN" -m accelerate.commands.launch)
  fi
}

for method in $(split_csv "$METHODS"); do
  [[ "$method" == "dove" ]] || {
    echo "Unsupported method: $method (expected: dove)" >&2
    exit 2
  }
done

mkdir -p "$OUTPUT_PATH"
resolve_launcher

for rate in $(split_csv "$RATES"); do
  model_args="pretrained=$PRETRAINED,max_num_frames=$MAX_NUM_FRAMES"
  model_args+=",min_pixels=$MIN_PIXELS,max_pixels=$MAX_PIXELS"
  model_args+=",attn_implementation=$ATTN_IMPLEMENTATION,enable_dove=True"
  model_args+=",compression_variant=dove,retention_ratio=$rate,expansion=$EXPANSION"
  model_args+=",pruning_layer=$PRUNING_LAYER,llm_retention_ratio=$LLM_RETENTION_RATIO"

  for task in $(split_csv "$TASKS"); do
    run_output="$OUTPUT_PATH/dove_r${rate}_${task}"
    cmd=(
      "${LAUNCHER[@]}"
      --main_process_port "$MAIN_PROCESS_PORT"
      --num_processes "$NUM_PROCESSES"
      --num_machines 1
      --mixed_precision no
      --dynamo_backend no
      -m lmms_eval
      --model qwen3_vl
      --model_args "$model_args"
      --tasks "$task"
      --batch_size "$BATCH_SIZE"
      --verbosity "$VERBOSITY"
      --output_path "$run_output"
    )
    [[ -z "$LIMIT" ]] || cmd+=(--limit "$LIMIT")
    [[ -z "$GEN_KWARGS" ]] || cmd+=(--gen_kwargs "$GEN_KWARGS")
    if [[ "$LOG_SAMPLES" == "1" || "$LOG_SAMPLES" == "true" || "$LOG_SAMPLES" == "True" ]]; then
      cmd+=(--log_samples --log_samples_suffix "qwen3_vl_dove_r${rate}")
    fi

    printf '[lmms-eval] model=Qwen3-VL method=DOVE rate=%s task=%s\n' "$rate" "$task"
    printf '[lmms-eval]'; printf ' %q' "${cmd[@]}"; printf '\n'
    [[ "${DRY_RUN:-0}" == "1" ]] || "${cmd[@]}"
  done
done
