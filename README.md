<div align="center">
<h1>🕊 DOVE: D-Optimal Visual Evidence for Extreme Video Token Compression</h1>
<h3>ICLR 2027</h3>
</div>

<div align="center">
<a href="https://gerard-devlin.github.io/DOVE/"><img src="https://img.shields.io/badge/Project-Page-2E7D48.svg?style=flat-square" alt="Project Page"></a> &nbsp;
<a href="https://openreview.net/forum?id=JTISUDVXnr"><img src="https://img.shields.io/badge/ICLR-2027-76C12B.svg?style=flat-square" alt="ICLR 2027"></a> &nbsp;
<a href="https://openreview.net/forum?id=JTISUDVXnr"><img src="https://img.shields.io/badge/Paper-OpenReview-8C1B13.svg?style=flat-square" alt="Paper OpenReview"></a> &nbsp;
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square" alt="License"></a>
</div>

<div align="center">
<p>
Zhijian Wu<sup>1</sup>, Youwen Xu<sup>2,1</sup>, Wenhui Liu<sup>3</sup>, Yefeng Zheng<sup>1</sup><br>
<sup>1</sup> Westlake University &nbsp;·&nbsp; <sup>2</sup> East China University of Science and Technology &nbsp;·&nbsp; <sup>3</sup> Fudan University
</p>
</div>

## 🔖 Table of Contents

1. [News](#-news)
2. [Todo List](#-todo-list)
3. [Highlights](#-highlights)
4. [Method](#-method)
5. [Installation](#-installation)
6. [Quickstart](#-quickstart)
7. [Interactive Demo](#interactive-demo)
8. [Evaluation](#-evaluation)
9. [Efficiency](#-efficiency)
10. [Repository Layout](#-repository-layout)
11. [Acknowledgement](#-acknowledgement)

## 🔥 News

- [2026.12.18] 🎉 Our paper **DOVE** has been accepted to **ICLR 2027**! See the paper on [OpenReview](https://openreview.net/forum?id=JTISUDVXnr).
- [2026.08.28] 🚀 Initialize the public DOVE repository.
- [2026.08.28] ✨ Release DOVE integrations for LLaVA-OneVision, LLaVA-Video, and Qwen3-VL.
- [2026.08.28] 📊 Release LMMs-Eval reproduction scripts and the Vanilla-versus-DOVE efficiency benchmark.

## 📋 Todo List

- [x] Release the DOVE compression implementation.
- [x] Support LLaVA-OneVision, LLaVA-Video, and Qwen3-VL.
- [x] Support evaluation with [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval).
- [x] Release reproducible efficiency measurement for prefilling and TTFT.
- [x] Release the paper and project page.

## ✨ Highlights

1. **Training-free and plug-and-play.** DOVE wraps an existing Video LLM without additional training or model-weight updates.
2. **D-optimal visual evidence coresets.** DOVE selects a compact, query-aware set of complementary visual tokens instead of ranking tokens independently.
3. **Designed for extreme compression.** Candidate screening, feature whitening, exchange refinement, and residual fusion preserve complementary evidence under very small token budgets.
4. **Broad model support.** The released implementation supports LLaVA-OneVision, LLaVA-Video, and Qwen3-VL through a unified public interface.

## 🌈 Method

<p align="center">
  <img src="./assets/DOVE_Framework_Method.svg" alt="DOVE Framework Method">
</p>

DOVE converts dense video features into a compact evidence coreset in four stages:

1. **Evidence characterization** combines attention, local detail, structural information, and query relevance.
2. **Candidate construction** screens the full visual sequence while preserving spatial and temporal coverage.
3. **D-optimal selection** maximizes the joint information volume of the retained evidence, followed by Fedorov-style exchange refinement.
4. **Residual fusion** assigns discarded evidence to selected anchors while keeping the final visual-token budget fixed.

The public release uses the paper configuration with D-optimal selection.

## 📦 Installation

We recommend [uv](https://github.com/astral-sh/uv) for environment and package management.

1. **Clone the repository and enter the project directory:**

```bash
git clone https://github.com/Gerard-Devlin/DOVE.git
cd DOVE
```

2. **Create the environment and install dependencies:**

```bash
uv sync
source .venv/bin/activate
```

An existing CUDA-enabled PyTorch environment can instead use:

```bash
pip install -e .
```

## 🚀 Quickstart

DOVE can be applied by wrapping a loaded model with the `dove()` function:

```python
from dove import dove

model = dove(
    model,
    retention_ratio=0.01,
    expansion=1.30,
    pruning_layer=20,
    llm_retention_ratio=0.1923076923,
)
```

The wrapper modifies the model in place and returns it. The parameters above are the released LLaVA configuration. For Qwen3-VL, use `expansion=1.25`, `pruning_layer=28`, and `llm_retention_ratio=0.1`.

Inference demos are provided in `playground/`. For example:

```bash
python playground/llava_ov_infer.py \
    --model_path "$MODEL" \
    --video_path assets/Qgr4dcsY-60.mp4 \
    --question "Describe the video in detail." \
    --num_frames 32 \
    --retention_ratio 0.05 \
    --enable_dove true
```

<a id="interactive-demo"></a>
## 🕊️ Interactive Demo

The Gradio demo runs Full Tokens and DOVE over the same sampled frames, then
shows both answers, the measured visual-token reduction, wall-clock generation
time, and DOVE's frame-level evidence allocation.

```bash
pip install -e ".[demo]"

NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
python playground/gradio_demo.py \
    --model-path "$MODEL" \
    --server-name 127.0.0.1 \
    --server-port 7860
```

Open `http://localhost:7860` locally, or forward port `7860` when the demo runs
on a remote server. Add `--share` only when you intentionally want Gradio to
create a temporary public link. The model is loaded lazily on the first run.
The displayed wall time is an interactive observation; use the dedicated
efficiency script below for paper-grade timing.

## 📊 Evaluation

All benchmark experiments use the bundled [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) integration. Set `PRETRAINED` to a local checkpoint when running offline. The default task list contains VideoMME, EgoSchema, LongVideoBench, and MVBench.

```bash
# LLaVA-OneVision
METHODS=dove RATES=0.01 bash scripts/llava_ov.sh

# LLaVA-Video
METHODS=dove RATES=0.01 bash scripts/llava_vid.sh

# Qwen3-VL
METHODS=dove RATES=0.01 bash scripts/qwen3_vl.sh
```

DOVE is exposed to LMMs-Eval through two model arguments:

```text
enable_dove=True,compression_variant=dove
```

Common environment overrides include `PRETRAINED`, `CUDA_VISIBLE_DEVICES`, `NUM_PROCESSES`, `TASKS`, `RATES`, and `OUTPUT_PATH`.

## ⚡ Efficiency

The efficiency benchmark compares uncompressed inference with DOVE on a fixed VideoMME manifest. It reports TFLOPs, vision encoding, compression, LLM forward, total prefilling, and time to first token (TTFT).

```bash
METHODS='vanilla dove' \
GPU=0 \
SAMPLE_COUNT=100 \
NUM_WARMUP=1 \
NUM_REPEATS=3 \
DOVE_USE_EXACT_CUDA_GRAPHS=1 \
bash scripts/efficiency/llava_ov.sh
```

The output directory contains raw JSONL records and JSON, CSV, Markdown, and LaTeX summaries.

## 📁 Repository Layout

```text
dove/                DOVE package and compression implementation
llava/               LLaVA model integration
lmms-eval/           Evaluation integration
scripts/             Evaluation and reproduction entry points
scripts/efficiency/  Vanilla-versus-DOVE timing
playground/          Minimal inference and interactive Gradio demos
tools/flops/         Theoretical FLOP calculators
```

## 👏 Acknowledgement

This repository derives portions of its model integration and project structure from [FlashVID](https://github.com/Fanziyang-v/FlashVID), released under the MIT License. It also builds on [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), [Hugging Face Transformers](https://github.com/huggingface/transformers), and the [Qwen-VL](https://github.com/QwenLM/Qwen3-VL) family. We thank the authors for their excellent open-source work. See [NOTICE](NOTICE) for the upstream copyright notices.
