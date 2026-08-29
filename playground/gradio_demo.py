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


CSS = r"""
:root {
  --dove-ink: #15161a;
  --dove-paper: #f7f8fa;
  --dove-line: #d7dae1;
  --dove-magenta: #d81b60;
  --dove-magenta-soft: #fbe8ef;
  --dove-teal: #176b66;
}

.gradio-container {
  max-width: 1240px !important;
  margin: 0 auto !important;
  color: var(--dove-ink) !important;
  font-family: "Aptos", "Trebuchet MS", sans-serif !important;
  background:
    linear-gradient(rgba(21, 22, 26, 0.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(21, 22, 26, 0.025) 1px, transparent 1px),
    var(--dove-paper) !important;
  background-size: 28px 28px !important;
}

.dove-hero {
  position: relative;
  overflow: hidden;
  margin: 12px 0 22px;
  padding: 34px 38px 30px;
  border: 1px solid var(--dove-ink);
  background: rgba(255, 255, 255, 0.94);
}

.dove-hero::after {
  content: "";
  position: absolute;
  right: -54px;
  bottom: -68px;
  width: 250px;
  height: 170px;
  border: 18px solid var(--dove-magenta);
  border-radius: 50%;
  opacity: 0.11;
  transform: rotate(-18deg);
}

.dove-kicker, .section-kicker {
  color: var(--dove-magenta);
  font-family: "Courier New", monospace;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}

.dove-hero h1 {
  max-width: 900px;
  margin: 8px 0 8px;
  font-family: "Baskerville", "Palatino Linotype", serif;
  font-size: clamp(34px, 5vw, 64px);
  font-weight: 600;
  line-height: 0.98;
  letter-spacing: -0.035em;
}

.dove-hero p {
  max-width: 760px;
  margin: 14px 0 0;
  color: #4b4e57;
  font-size: 16px;
  line-height: 1.55;
}

.dove-card {
  border: 1px solid var(--dove-line) !important;
  border-radius: 4px !important;
  background: rgba(255, 255, 255, 0.96) !important;
  box-shadow: 0 12px 32px rgba(28, 32, 44, 0.06) !important;
}

.answer-card {
  min-height: 210px;
  padding: 18px 20px;
  border-top: 4px solid #555a65 !important;
}

.answer-card.dove-answer {
  border-top-color: var(--dove-magenta) !important;
}

.answer-card h3 {
  margin-top: 0;
  font-family: "Baskerville", "Palatino Linotype", serif;
  font-size: 24px;
}

#run-button {
  min-height: 48px;
  border: 1px solid var(--dove-magenta) !important;
  border-radius: 2px !important;
  background: var(--dove-magenta) !important;
  color: white !important;
  font-weight: 700 !important;
  letter-spacing: 0.02em;
}

#run-button:hover { filter: brightness(0.92); }

.metric-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1px;
  overflow: hidden;
  border: 1px solid var(--dove-line);
  background: var(--dove-line);
}

.metric-cell {
  min-height: 96px;
  padding: 15px 16px;
  background: white;
}

.metric-cell.accent { background: var(--dove-magenta-soft); }
.metric-label { color: #666b76; font-size: 11px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
.metric-value { margin-top: 6px; font-family: "Baskerville", serif; font-size: 30px; line-height: 1; }
.metric-note { margin-top: 7px; color: #666b76; font-size: 12px; }

.evidence-panel {
  padding: 18px 20px 14px;
  border: 1px solid var(--dove-line);
  background: white;
}

.evidence-title { margin-bottom: 5px; font-family: "Baskerville", serif; font-size: 21px; font-weight: 700; }
.evidence-subtitle { margin-bottom: 14px; color: #696d76; font-size: 12px; }
.evidence-strip { display: flex; align-items: flex-end; gap: 3px; height: 86px; padding-top: 8px; border-bottom: 1px solid var(--dove-ink); }
.evidence-frame { position: relative; flex: 1; min-width: 3px; background: linear-gradient(180deg, var(--dove-magenta), #a40f45); }
.evidence-frame::after { content: attr(data-frame); position: absolute; bottom: -17px; left: 50%; color: #8a8e97; font: 8px "Courier New", monospace; transform: translateX(-50%); }
.evidence-caption { margin-top: 24px; color: var(--dove-teal); font: 700 11px "Courier New", monospace; letter-spacing: .04em; }

.status-line { color: #626772; font-family: "Courier New", monospace; font-size: 12px; }

@media (max-width: 760px) {
  .dove-hero { padding: 26px 22px; }
  .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .evidence-frame::after { display: none; }
}
"""


HERO = """
<section class="dove-hero">
  <div class="dove-kicker">Interactive evidence coreset laboratory</div>
  <h1>From token scores<br>to evidence volume.</h1>
  <p>Ask one question over one video. The same LLaVA-OneVision checkpoint
  answers with all visual tokens and with DOVE's compact D-optimal evidence
  coreset, making the accuracy-efficiency tradeoff visible.</p>
</section>
"""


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
        input_ids, images, image_sizes = prepared
        config = self.model.dove_config
        config.retention_ratio = float(retention_ratio)
        config.expansion = float(expansion)
        config.llm_retention_ratio = float(inner_retention)
        config.last_dove_diagnostics = {}

        model_device = next(self.model.parameters()).device
        torch.cuda.synchronize(model_device)
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=images,
                image_sizes=image_sizes,
                modalities=["video"],
                do_sample=False,
                use_cache=True,
                max_new_tokens=int(max_new_tokens),
            )
        torch.cuda.synchronize(model_device)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        answer = self.tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True,
        )[0].strip()
        diagnostics = dict(getattr(config, "last_dove_diagnostics", {}))
        diagnostics["wall_time_ms"] = elapsed_ms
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
    ) -> tuple[str, str, str, str, str]:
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
                progress(0.94, desc="Rendering evidence volume")

                metrics = _metrics_html(full_stats, dove_stats)
                evidence = _evidence_html(dove_stats, int(num_frames))
                status = (
                    f"Completed on {Path(path).name} · {int(num_frames)} frames · "
                    f"nominal retention {retention_percent:g}%"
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


def _metrics_html(full: dict[str, Any], compressed: dict[str, Any]) -> str:
    raw_tokens = _int_stat(compressed, "raw_tokens") or _int_stat(full, "raw_tokens")
    dove_tokens = _int_stat(compressed, "output_tokens")
    inner_tokens = _int_stat(compressed, "inner_tokens", dove_tokens)
    full_time = float(full.get("wall_time_ms", 0.0))
    dove_time = float(compressed.get("wall_time_ms", 0.0))
    reduction = raw_tokens / max(1, dove_tokens)
    speedup = full_time / max(1e-6, dove_time)
    return f"""
    <div class="metric-grid">
      <div class="metric-cell">
        <div class="metric-label">Raw visual tokens</div>
        <div class="metric-value">{raw_tokens:,}</div>
        <div class="metric-note">Full-token evidence field</div>
      </div>
      <div class="metric-cell accent">
        <div class="metric-label">DOVE outer coreset</div>
        <div class="metric-value">{dove_tokens:,}</div>
        <div class="metric-note">{reduction:.1f}× fewer visual tokens</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">Inner-LLM tokens</div>
        <div class="metric-value">{inner_tokens:,}</div>
        <div class="metric-note">After layer-wise pruning</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">Demo wall time</div>
        <div class="metric-value">{speedup:.2f}×</div>
        <div class="metric-note">Full {full_time:.0f} ms · DOVE {dove_time:.0f} ms · interactive only</div>
      </div>
    </div>
    """


def _evidence_html(stats: dict[str, Any], num_frames: int) -> str:
    raw_tokens = _int_stat(stats, "raw_tokens")
    plan = stats.get("plan")
    indices = getattr(plan, "anchor_indices", None)
    if not torch.is_tensor(indices) or raw_tokens <= 0 or raw_tokens % num_frames:
        return """
        <div class="evidence-panel">
          <div class="evidence-title">Evidence volume by frame</div>
          <div class="evidence-subtitle">Frame-level anchor diagnostics are unavailable for this video.</div>
        </div>
        """

    tokens_per_frame = raw_tokens // num_frames
    frame_ids = torch.div(
        indices.detach().to(device="cpu", dtype=torch.long),
        tokens_per_frame,
        rounding_mode="floor",
    ).clamp(0, num_frames - 1)
    counts = torch.bincount(frame_ids, minlength=num_frames).tolist()
    peak = max(1, max(counts))
    bars = []
    for frame, count in enumerate(counts, start=1):
        height = 8 + 70 * count / peak
        bars.append(
            f'<div class="evidence-frame" data-frame="{frame}" '
            f'title="Frame {frame}: {count} anchors" style="height:{height:.1f}px"></div>'
        )
    selected_frames = sum(count > 0 for count in counts)
    return f"""
    <div class="evidence-panel">
      <div class="evidence-title">Evidence volume by frame</div>
      <div class="evidence-subtitle">Each bar is the number of D-optimal anchor tokens retained from one sampled frame.</div>
      <div class="evidence-strip">{''.join(bars)}</div>
      <div class="evidence-caption">{selected_frames}/{num_frames} frames contribute to the final evidence coreset</div>
    </div>
    """


def build_demo(runtime: DemoRuntime) -> gr.Blocks:
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.rose,
        secondary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.gray,
    )
    with gr.Blocks(
        title="DOVE · Evidence Volume Demo",
        theme=theme,
        css=CSS,
    ) as demo:
        gr.HTML(HERO)

        with gr.Row(equal_height=True):
            with gr.Column(scale=6, elem_classes=["dove-card"]):
                video = gr.Video(label="Video evidence", sources=["upload"])
            with gr.Column(scale=5, elem_classes=["dove-card"]):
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
                    value=128,
                    step=16,
                    label="Maximum answer tokens",
                )
                run = gr.Button("Compare full tokens with DOVE", elem_id="run-button")
                status = gr.Markdown(
                    "Model weights load on the first request.",
                    elem_classes=["status-line"],
                )

        gr.HTML('<div class="section-kicker">Answers · same model, same frames, same question</div>')
        with gr.Row(equal_height=True):
            with gr.Column(elem_classes=["dove-card", "answer-card"]):
                gr.Markdown("### Full Tokens")
                full_answer = gr.Markdown("Run a comparison to see the uncompressed answer.")
            with gr.Column(elem_classes=["dove-card", "answer-card", "dove-answer"]):
                gr.Markdown("### DOVE")
                dove_answer = gr.Markdown("Run a comparison to see the evidence-coreset answer.")

        metrics = gr.HTML()
        evidence = gr.HTML()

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
