"""Interactive Full-Tokens versus DOVE comparison for LLaVA-OneVision."""

from __future__ import annotations

import argparse
import copy
import sys
import threading
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) != sys.path[0]:
    sys.path.insert(0, str(ROOT))

import gradio as gr
import numpy as np
import torch
from decord import VideoReader, cpu


EXPANSION = 1.30
PRUNING_LAYER = 20
INNER_RETENTION = 0.1923076923


class DemoRuntime:
    def __init__(self, model_path: str, device: str) -> None:
        self.model_path = model_path
        self.device = device
        self._lock = threading.Lock()
        self._loaded = False
        self.tokenizer: Any = None
        self.model: Any = None
        self.image_processor: Any = None
        self.conv_templates: Any = None
        self.default_image_token: str = ""
        self.image_token_index: int = 0
        self.tokenizer_image_token: Any = None

    def load(self) -> None:
        if self._loaded:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("The DOVE Gradio demo requires a CUDA GPU.")
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token
        from llava.model.builder import load_pretrained_model

        from dove import dove

        tokenizer, model, image_processor, _ = load_pretrained_model(
            self.model_path,
            None,
            "llava_qwen",
            device_map=self.device,
            attn_implementation="flash_attention_2",
            multimodal=True,
        )
        model.eval()
        self.model = dove(
            model,
            retention_ratio=0.01,
            expansion=EXPANSION,
            pruning_layer=PRUNING_LAYER,
            llm_retention_ratio=INNER_RETENTION,
        )
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.conv_templates = conv_templates
        self.default_image_token = DEFAULT_IMAGE_TOKEN
        self.image_token_index = IMAGE_TOKEN_INDEX
        self.tokenizer_image_token = tokenizer_image_token
        self._loaded = True

    @staticmethod
    def _video_path(value: Any) -> str:
        if isinstance(value, (str, Path)):
            return str(value)
        if isinstance(value, dict):
            for key in ("path", "video"):
                if value.get(key):
                    return str(value[key])
        if isinstance(value, (tuple, list)) and value:
            return str(value[0])
        raise ValueError("Upload a video before running the comparison.")

    @staticmethod
    def _load_frames(video_path: str, num_frames: int) -> np.ndarray:
        reader = VideoReader(video_path, ctx=cpu(0))
        if len(reader) == 0:
            raise ValueError("The uploaded video contains no readable frames.")
        frame_ids = np.linspace(
            0,
            len(reader) - 1,
            int(num_frames),
            dtype=int,
        )
        return reader.get_batch(frame_ids.tolist()).asnumpy()

    def _prepare(self, frames: np.ndarray, question: str) -> tuple[Any, ...]:
        model_device = next(self.model.parameters()).device
        model_dtype = next(self.model.parameters()).dtype
        pixels = self.image_processor.preprocess(
            frames,
            return_tensors="pt",
        )["pixel_values"].to(device=model_device, dtype=model_dtype)

        conversation = copy.deepcopy(self.conv_templates["qwen_1_5"])
        conversation.append_message(
            conversation.roles[0],
            f"{self.default_image_token}\n{question.strip()}",
        )
        conversation.append_message(conversation.roles[1], None)
        input_ids = self.tokenizer_image_token(
            conversation.get_prompt(),
            self.tokenizer,
            self.image_token_index,
            return_tensors="pt",
        ).unsqueeze(0).to(model_device)
        image_sizes = [(int(frame.shape[1]), int(frame.shape[0])) for frame in frames]
        return input_ids, [pixels], image_sizes

    def _generate(
        self,
        prepared: tuple[Any, ...],
        *,
        retention_ratio: float,
        expansion: float,
        inner_retention: float,
        max_new_tokens: int,
    ) -> tuple[str, float, dict[str, Any]]:
        from playground.bench_efficiency import StageTimer

        input_ids, images, image_sizes = prepared
        config = self.model.dove_config
        config.retention_ratio = float(retention_ratio)
        config.expansion = float(expansion)
        config.llm_retention_ratio = float(inner_retention)

        model_device = next(self.model.parameters()).device

        def generate(token_limit: int) -> torch.Tensor:
            return self.model.generate(
                input_ids.clone(),
                images=[tensor.clone() for tensor in images],
                image_sizes=image_sizes,
                modalities=["video"],
                do_sample=False,
                use_cache=True,
                max_new_tokens=int(token_limit),
            )

        # Warm each configuration before collecting CUDA-event timings.
        with torch.inference_mode():
            generate(1)
        torch.cuda.synchronize(model_device)
        config.last_dove_diagnostics = {}

        timer = StageTimer(
            self.model,
            accelerated=float(retention_ratio) < 1.0,
        )
        timer.install()
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                output_ids = generate(int(max_new_tokens))
            stage_times = timer.read()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        finally:
            timer.close()

        answer = self.tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True,
        )[0].strip()
        diagnostics = dict(getattr(config, "last_dove_diagnostics", {}))
        vision_ms = float(stage_times["vision_encoding"])
        compression_ms = float(stage_times.get("compression", 0.0))
        llm_ms = float(stage_times["llm_forward"])
        diagnostics.update(
            {
                "generation_wall_time_ms": elapsed_ms,
                "vision_encoding_ms": vision_ms,
                "compression_ms": compression_ms,
                "llm_forward_ms": llm_ms,
                "prefilling_total_ms": compression_ms + llm_ms,
                "ttft_ms": vision_ms + compression_ms + llm_ms,
            }
        )
        diagnostics["inner_tokens"] = getattr(config, "llm_token_length", None)
        diagnostics["plan"] = getattr(config, "_dove_plan", None)
        return answer, elapsed_ms, diagnostics

    def compare(
        self,
        video: Any,
        question: str,
        retention_percent: float,
        num_frames: int,
        max_new_tokens: int,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[str, str, list[list[str]], list[list[int]], str]:
        if not question or not question.strip():
            raise gr.Error("Enter a question about the video.")
        path = self._video_path(video)
        ratio = float(retention_percent) / 100.0
        if not 0.0 < ratio <= 1.0:
            raise gr.Error("Retention ratio must be between 0% and 100%.")

        with self._lock:
            try:
                progress(0.04, desc="Loading LLaVA-OneVision")
                self.load()
                progress(0.12, desc="Sampling video frames")
                frames = self._load_frames(path, int(num_frames))
                prepared = self._prepare(frames, question)

                progress(0.24, desc="Running full-token inference")
                full_answer, _, full_stats = self._generate(
                    prepared,
                    retention_ratio=1.0,
                    expansion=1.0,
                    inner_retention=1.0,
                    max_new_tokens=max_new_tokens,
                )

                progress(0.62, desc="Constructing D-optimal evidence coreset")
                dove_answer, _, dove_stats = self._generate(
                    prepared,
                    retention_ratio=ratio,
                    expansion=EXPANSION,
                    inner_retention=INNER_RETENTION,
                    max_new_tokens=max_new_tokens,
                )
                progress(0.94, desc="Preparing comparison")

                metrics = _metrics_table(full_stats, dove_stats)
                evidence = _evidence_table(dove_stats, int(num_frames))
                status = (
                    f"Completed on {Path(path).name} · {int(num_frames)} frames · "
                    f"nominal retention {retention_percent:g}% · "
                    "CUDA-event timings exclude model loading and text decoding"
                )
                progress(1.0, desc="Complete")
                return full_answer, dove_answer, metrics, evidence, status
            except gr.Error:
                raise
            except Exception as error:
                raise gr.Error(f"Inference failed: {error}") from error


def _int_stat(stats: dict[str, Any], key: str, default: int = 0) -> int:
    value = stats.get(key, default)
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _metrics_table(
    full: dict[str, Any], compressed: dict[str, Any]
) -> list[list[str]]:
    raw_tokens = _int_stat(compressed, "raw_tokens") or _int_stat(full, "raw_tokens")
    dove_tokens = _int_stat(compressed, "output_tokens")
    inner_tokens = _int_stat(compressed, "inner_tokens", dove_tokens)
    reduction = raw_tokens / max(1, dove_tokens)
    full_prefill = float(full.get("prefilling_total_ms", 0.0))
    dove_prefill = float(compressed.get("prefilling_total_ms", 0.0))
    full_ttft = float(full.get("ttft_ms", 0.0))
    dove_ttft = float(compressed.get("ttft_ms", 0.0))
    prefill_speedup = full_prefill / max(1e-6, dove_prefill)
    ttft_speedup = full_ttft / max(1e-6, dove_ttft)
    return [
        ["Visual tokens", f"{raw_tokens:,}", f"{dove_tokens:,}"],
        ["Inner-LLM tokens", f"{raw_tokens:,}", f"{inner_tokens:,}"],
        ["Token reduction", "1.0x", f"{reduction:.1f}x"],
        ["Compression (ms)", "0.0", f"{float(compressed.get('compression_ms', 0.0)):.1f}"],
        ["LLM prefill (ms)", f"{float(full.get('llm_forward_ms', 0.0)):.1f}", f"{float(compressed.get('llm_forward_ms', 0.0)):.1f}"],
        ["Prefilling total (ms)", f"{full_prefill:.1f}", f"{dove_prefill:.1f}"],
        ["Prefill speedup", "1.00x", f"{prefill_speedup:.2f}x"],
        ["TTFT (ms)", f"{full_ttft:.1f}", f"{dove_ttft:.1f}"],
        ["TTFT speedup", "1.00x", f"{ttft_speedup:.2f}x"],
    ]


def _evidence_table(stats: dict[str, Any], num_frames: int) -> list[list[int]]:
    raw_tokens = _int_stat(stats, "raw_tokens")
    plan = stats.get("plan")
    indices = getattr(plan, "anchor_indices", None)
    if not torch.is_tensor(indices) or raw_tokens <= 0 or raw_tokens % num_frames:
        return []

    tokens_per_frame = raw_tokens // num_frames
    frame_ids = torch.div(
        indices.detach().to(device="cpu", dtype=torch.long),
        tokens_per_frame,
        rounding_mode="floor",
    ).clamp(0, num_frames - 1)
    counts = torch.bincount(frame_ids, minlength=num_frames).tolist()
    return [[frame, count] for frame, count in enumerate(counts, start=1)]


def build_demo(runtime: DemoRuntime) -> gr.Blocks:
    with gr.Blocks(title="DOVE Demo") as demo:
        gr.Markdown(
            '<div align="center"><h1>DOVE</h1>'
            '<a href="https://github.com/Gerard-Devlin/DOVE">'
            '<img src="https://img.shields.io/badge/GitHub-DOVE-181717?logo=github" '
            'alt="GitHub"></a></div>'
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=1):
                video = gr.Video(label="Video", sources=["upload"])
            with gr.Column(scale=1):
                question = gr.Textbox(
                    label="Question",
                    value="What is happening in this video?",
                    lines=3,
                    placeholder="Ask about an action, object, count, or temporal event…",
                )
                with gr.Row():
                    retention = gr.Slider(
                        minimum=0.5,
                        maximum=10.0,
                        value=1.0,
                        step=0.5,
                        label="DOVE retention (%)",
                    )
                    frames = gr.Dropdown(
                        choices=[16, 32, 64],
                        value=32,
                        label="Sampled frames",
                    )
                max_new_tokens = gr.Slider(
                    minimum=16,
                    maximum=512,
                    value=64,
                    step=16,
                    label="Maximum answer tokens",
                )
                run = gr.Button("Run comparison", variant="primary")
                status = gr.Markdown("Model loads on the first run.")

        gr.Markdown("## Answers")
        with gr.Row(equal_height=True):
            full_answer = gr.Textbox(
                label="Full Tokens", lines=5, interactive=False
            )
            dove_answer = gr.Textbox(label="DOVE", lines=5, interactive=False)

        metrics = gr.Dataframe(
            headers=["Metric", "Full Tokens", "DOVE"],
            datatype=["str", "str", "str"],
            interactive=False,
            label="Summary",
        )
        with gr.Accordion("DOVE frame evidence", open=False):
            evidence = gr.Dataframe(
                headers=["Frame", "Selected anchors"],
                datatype=["number", "number"],
                interactive=False,
            )

        run.click(
            fn=runtime.compare,
            inputs=[video, question, retention, frames, max_new_tokens],
            outputs=[full_answer, dove_answer, metrics, evidence, status],
        )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="lmms-lab/llava-onevision-qwen2-7b-ov",
        help="Local checkpoint path or Hugging Face model id.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = DemoRuntime(args.model_path, args.device)
    demo = build_demo(runtime)
    demo.queue(max_size=8, default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
