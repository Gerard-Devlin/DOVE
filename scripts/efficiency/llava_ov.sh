#!/usr/bin/env bash
set -euo pipefail

# Reproducible Vanilla-versus-DOVE timing on a fixed VideoMME manifest.
ROOT="${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-lmms-lab/llava-onevision-qwen2-7b-ov}"
DATASET_JSONL="${DATASET_JSONL:-$ROOT/assets/videomme.jsonl}"
VIDEO_ROOT="${VIDEO_ROOT:-${HF_HOME:-$HOME/.cache/huggingface}/videomme/data}"

GPU="${GPU:-0}"
SAMPLE_COUNT="${SAMPLE_COUNT:-100}"
NUM_WARMUP="${NUM_WARMUP:-1}"
NUM_REPEATS="${NUM_REPEATS:-3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
SEED="${SEED:-20260813}"
METHODS="${METHODS:-vanilla dove}"
DOVE_RETENTION_RATIO="${DOVE_RETENTION_RATIO:-0.01}"
SUMMARIZE="${SUMMARIZE:-1}"
PROFILE_DOVE_PHASES="${PROFILE_DOVE_PHASES:-0}"
DOVE_USE_EXACT_CUDA_GRAPHS="${DOVE_USE_EXACT_CUDA_GRAPHS:-1}"
DOVE_AUDIT_EXACT_OPTIMIZATIONS="${DOVE_AUDIT_EXACT_OPTIMIZATIONS:-0}"
REQUIRE_GPU_NAME="${REQUIRE_GPU_NAME:-}"
OUT="${OUT:-$ROOT/logs/efficiency/llavaov_dove_$(date +%Y%m%d_%H%M%S)}"

RAW_DIR="$OUT/raw"
MANIFEST="$OUT/efficiency_manifest.jsonl"
mkdir -p "$RAW_DIR" "${TMPDIR:-/tmp}"

export PYTHONPATH="$ROOT/lmms-eval:$ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

test -f "$DATASET_JSONL" || {
  echo "VideoMME JSONL not found: $DATASET_JSONL" >&2
  exit 1
}
test -d "$VIDEO_ROOT" || {
  echo "VideoMME video root not found: $VIDEO_ROOT" >&2
  exit 1
}

for method in $METHODS; do
  [[ "$method" == "vanilla" || "$method" == "dove" ]] || {
    echo "Unsupported efficiency method: $method" >&2
    exit 2
  }
done
[[ " ${METHODS} " == *" vanilla "* ]] || {
  echo "METHODS must include vanilla for speedup normalization" >&2
  exit 2
}

echo "============================================================"
echo "LLaVA-OneVision efficiency benchmark"
echo "methods=$METHODS GPU=$GPU samples=$SAMPLE_COUNT"
echo "warmup=$NUM_WARMUP repeats=$NUM_REPEATS frames=32"
echo "dove_retention=$DOVE_RETENTION_RATIO output=$OUT"
echo "============================================================"

"$PYTHON_BIN" playground/bench_efficiency.py manifest \
  --dataset-jsonl "$DATASET_JSONL" \
  --output "$MANIFEST" \
  --sample-count "$SAMPLE_COUNT" \
  --seed "$SEED"

for method in $METHODS; do
  retention="$DOVE_RETENTION_RATIO"
  [[ "$method" != "vanilla" ]] || retention="1.0"

  echo "[$(date)] method=$method retention=$retention"
  CUDA_VISIBLE_DEVICES="$GPU" \
    DOVE_PROFILE_PHASES="$PROFILE_DOVE_PHASES" \
    DOVE_USE_EXACT_CUDA_GRAPHS="$DOVE_USE_EXACT_CUDA_GRAPHS" \
    DOVE_AUDIT_EXACT_OPTIMIZATIONS="$DOVE_AUDIT_EXACT_OPTIMIZATIONS" \
    "$PYTHON_BIN" playground/bench_efficiency.py run \
      --method "$method" \
      --model-path "$MODEL_PATH" \
      --model-name llava_qwen \
      --manifest "$MANIFEST" \
      --video-root "$VIDEO_ROOT" \
      --output "$RAW_DIR/$method.jsonl" \
      --retention-ratio "$retention" \
      --device cuda:0 \
      --num-frames 32 \
      --num-warmup "$NUM_WARMUP" \
      --num-repeats "$NUM_REPEATS" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --require-gpu-name "$REQUIRE_GPU_NAME"
done

if [[ "$SUMMARIZE" == "1" ]]; then
  "$PYTHON_BIN" playground/bench_efficiency.py summarize \
    --input-dir "$RAW_DIR" \
    --output-dir "$OUT" \
    --manifest "$MANIFEST" \
    --num-warmup "$NUM_WARMUP" \
    --num-repeats "$NUM_REPEATS" \
    --methods $METHODS
fi

echo "Efficiency benchmark complete: $OUT"
echo "Table: $OUT/efficiency_table.md"
