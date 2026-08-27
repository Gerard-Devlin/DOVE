#!/usr/bin/env bash
set -euo pipefail

# LLaVA-Video evaluation for the released DOVE configuration.
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$PWD:$PWD/lmms-eval:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DECORD_EOF_RETRY_MAX="${DECORD_EOF_RETRY_MAX:-20480}"
export LMMS_EVAL_SERIALIZE_DATASET_LOAD="${LMMS_EVAL_SERIALIZE_DATASET_LOAD:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE="${ACCELERATE:-accelerate}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-18889}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

PRETRAINED="${PRETRAINED:-lmms-lab/LLaVA-Video-7B-Qwen2}"
METHODS="${METHODS:-dove}"
RATES="${RATES:-0.01}"
TASKS="${TASKS:-videomme,egoschema_subset,egoschema,longvideobench_val_v,mvbench}"
OUTPUT_PATH="${OUTPUT_PATH:-./logs/lmms_eval/llava_video_dove}"
LIMIT="${LIMIT:-}"
LOG_SAMPLES="${LOG_SAMPLES:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"

MAX_FRAMES_NUM="${MAX_FRAMES_NUM:-64}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
EXPANSION="${EXPANSION:-1.30}"
PRUNING_LAYER="${PRUNING_LAYER:-20}"
LLM_RETENTION_RATIO="${LLM_RETENTION_RATIO:-0.1923076923}"
STRICT_TOKEN_BUDGET="${STRICT_TOKEN_BUDGET:-False}"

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
  model_args="pretrained=$PRETRAINED,model_name=llava_qwen,conv_template=qwen_1_5"
  model_args+=",mm_spatial_pool_mode=average,mm_newline_position=frame"
  model_args+=",max_frames_num=$MAX_FRAMES_NUM,force_sample=True,add_time_instruction=False"
  model_args+=",attn_implementation=$ATTN_IMPLEMENTATION,enable_dove=True"
  model_args+=",compression_variant=dove,retention_ratio=$rate,expansion=$EXPANSION"
  model_args+=",pruning_layer=$PRUNING_LAYER,llm_retention_ratio=$LLM_RETENTION_RATIO"
  model_args+=",strict_token_budget=$STRICT_TOKEN_BUDGET"

  for task in $(split_csv "$TASKS"); do
    run_output="$OUTPUT_PATH/dove_r${rate}_${task}"
    cmd=(
      "${LAUNCHER[@]}"
      --main_process_port "$MAIN_PROCESS_PORT"
      --num_processes "$NUM_PROCESSES"
      -m lmms_eval
      --model llava_vid
      --model_args "$model_args"
      --tasks "$task"
      --batch_size "$BATCH_SIZE"
      --output_path "$run_output"
    )
    [[ -z "$LIMIT" ]] || cmd+=(--limit "$LIMIT")
    if [[ "$LOG_SAMPLES" == "1" || "$LOG_SAMPLES" == "true" || "$LOG_SAMPLES" == "True" ]]; then
      cmd+=(--log_samples --log_samples_suffix "llava_video_dove_r${rate}")
    fi

    printf '[lmms-eval] model=LLaVA-Video method=DOVE rate=%s task=%s\n' "$rate" "$task"
    printf '[lmms-eval]'; printf ' %q' "${cmd[@]}"; printf '\n'
    [[ "${DRY_RUN:-0}" == "1" ]] || "${cmd[@]}"
  done
done
