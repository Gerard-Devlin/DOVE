# DOVE: D-Optimal Visual Evidence Coresets for Extreme Video Token Compression

<div align="center">
<!-- Author information intentionally left blank. -->
<a href="https://github.com/Gerard-Devlin/DOVE"><img src="https://img.shields.io/badge/Project-DOVE-2F6B5F.svg" alt="Project"></a> &nbsp;
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License"></a> &nbsp;
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python"></a> &nbsp;
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg" alt="PyTorch"></a> &nbsp;
<a href="https://huggingface.co/"><img src="https://img.shields.io/badge/Transformers-4.57-FFD21E.svg" alt="Transformers"></a>
</div>

## 🔖 Table of Contents

1. [News](#-news)
2. [Todo List](#-todo-list)
3. [Highlights](#-highlights)
4. [Method](#-method)
5. [Installation](#-installation)
6. [Quickstart](#-quickstart)
7. [Evaluation](#-evaluation)
8. [Efficiency](#-efficiency)
9. [Repository Layout](#-repository-layout)
10. [Acknowledgement](#-acknowledgement)
11. [Citation](#-citation)

## 🔥 News

- [2026.08.28] 🚀 Initialize the public DOVE repository.
- [2026.08.28] ✨ Release DOVE integrations for LLaVA-OneVision, LLaVA-Video, Qwen2.5-VL, and Qwen3-VL.
- [2026.08.28] 📊 Release LMMs-Eval reproduction scripts and the Vanilla-versus-DOVE efficiency benchmark.

## 📋 Todo List

- [x] Release the DOVE compression implementation.
- [x] Support LLaVA-OneVision, LLaVA-Video, Qwen2.5-VL, and Qwen3-VL.
- [x] Support evaluation with [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval).
- [x] Release reproducible efficiency measurement for prefilling and TTFT.
- [ ] Release the paper and project page.

## ✨ Highlights

1. **Training-free and plug-and-play.** DOVE wraps an existing Video LLM without additional training or model-weight updates.
2. **D-optimal visual evidence coresets.** DOVE selects a compact, query-aware set of complementary visual tokens instead of ranking tokens independently.
3. **Designed for extreme compression.** Candidate screening, feature whitening, exchange refinement, and residual fusion preserve complementary evidence under very small token budgets.
4. **Broad model support.** The released implementation supports LLaVA-OneVision, LLaVA-Video, Qwen2.5-VL, and Qwen3-VL through a unified public interface.

## 🌈 Method

DOVE converts dense video features into a compact evidence coreset in four stages:

1. **Evidence characterization** combines attention, local detail, structural information, and query relevance.
2. **Candidate construction** screens the full visual sequence while preserving spatial and temporal coverage.
3. **D-optimal selection** maximizes the joint information volume of the retained evidence, followed by Fedorov-style exchange refinement.
4. **Residual fusion** assigns discarded evidence to selected anchors while keeping the final visual-token budget fixed.

The public release uses the paper configuration: certificate allocation is fixed to zero, trajectory/event features are disabled, and the production selector is fixed to D-optimal selection.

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
    --video_path assets/Qgr4dcsY-60.mp4 \
    --question "Describe the video in detail." \
    --num_frames 32 \
    --enable_dove true
```

## 📊 Evaluation

All benchmark experiments use the bundled [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) integration. Set `PRETRAINED` to a local checkpoint when running offline. The default task list contains VideoMME, EgoSchema, LongVideoBench, and MVBench.

```bash
# LLaVA-OneVision
METHODS=dove RATES=0.01 bash scripts/llava_ov.sh

# LLaVA-Video
METHODS=dove RATES=0.01 bash scripts/llava_vid.sh

# Qwen2.5-VL
METHODS=dove RATES=0.01 bash scripts/qwen2_5_vl.sh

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
playground/          Minimal inference demos and dataset utilities
tools/flops/         Theoretical FLOP calculators
```

## 👏 Acknowledgement

This repository derives portions of its model integration and project structure from [FlashVID](https://github.com/Fanziyang-v/FlashVID), released under the MIT License. It also builds on [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), [Hugging Face Transformers](https://github.com/huggingface/transformers), and the [Qwen-VL](https://github.com/QwenLM/Qwen3-VL) family. We thank the authors for their excellent open-source work. See [NOTICE](NOTICE) for the upstream copyright notices.

## 📜 Citation

If you find DOVE useful in your research, please consider citing:

```bibtex
@article{dove2026,
    title  = {DOVE: D-Optimal Visual Evidence Coresets for Extreme Video Token Compression},
    author = {},
    year   = {2026}
}
```
