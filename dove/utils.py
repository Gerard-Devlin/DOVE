from typing import Iterable, Optional, Tuple

import math
import torch

from .configuration_dove import DoveConfig
from .token_selection import attn_based_token_selection


def extract_question_features(
    input_ids: Optional[torch.Tensor],
    inputs_embeds: Optional[torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
    invalid_token_ids: Optional[Iterable[int]] = None,
    batch_index: int = 0,
) -> Optional[torch.Tensor]:
    """Extract text/question token embeddings for question-aware token reweighting."""
    if input_ids is None or inputs_embeds is None:
        return None
    if input_ids.ndim != 2 or inputs_embeds.ndim != 3:
        return None
    if batch_index >= input_ids.shape[0] or batch_index >= inputs_embeds.shape[0]:
        return None

    token_ids = input_ids[batch_index]
    token_mask = torch.ones_like(token_ids, dtype=torch.bool)

    if attention_mask is not None and attention_mask.ndim == 2:
        attn = attention_mask[batch_index]
        token_mask &= attn.bool() if attn.dtype == torch.bool else attn > 0

    if invalid_token_ids is not None:
        invalid_mask = torch.zeros_like(token_mask)
        for token_id in invalid_token_ids:
            if token_id is None:
                continue
            invalid_mask |= token_ids == int(token_id)
        token_mask &= ~invalid_mask

    if not token_mask.any():
        return None
    return inputs_embeds[batch_index, token_mask]


def dove_compression(
    video_features: torch.Tensor,
    cls_attention: torch.Tensor,
    dove_config: DoveConfig,
    question_features: Optional[torch.Tensor] = None,
    deepstack_features: Optional[list[torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the single released DOVE compression path."""
    del deepstack_features
    dove_config._dove_plan = None
    from .compression import dove_compression as _compress

    return _compress(
        video_features=video_features,
        cls_attention=cls_attention,
        dove_config=dove_config,
        question_features=question_features,
    )


def maybe_apply_decode_policy(
    hidden_states: torch.Tensor,
    causal_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    cache_position: Optional[torch.Tensor],
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    dove_config: DoveConfig,
    layer_idx: int,
    is_prefill: bool,
):
    """Decode-stage scaffold for Route3; default policy keeps behavior unchanged."""
    if is_prefill:
        return hidden_states, causal_mask, position_ids, cache_position, position_embeddings

    policy = str(getattr(dove_config, "decode_policy", "none") or "none").strip().lower()
    if policy in ("none", "off", "disabled"):
        return hidden_states, causal_mask, position_ids, cache_position, position_embeddings

    # Reserved policy name for future implementation; currently no-op with strict validation.
    if policy == "static_kv_budget":
        budget = float(getattr(dove_config, "decode_kv_budget_ratio", 1.0))
        update_interval = int(getattr(dove_config, "decode_update_interval", 4))
        start_layer = int(getattr(dove_config, "decode_start_layer", 0))
        if not (0.0 < budget <= 1.0):
            raise ValueError(f"decode_kv_budget_ratio must be in (0, 1], got {budget}")
        if update_interval <= 0:
            raise ValueError(f"decode_update_interval must be > 0, got {update_interval}")
        if start_layer < 0:
            raise ValueError(f"decode_start_layer must be >= 0, got {start_layer}")
        return hidden_states, causal_mask, position_ids, cache_position, position_embeddings

    raise ValueError(
        f"Unsupported decode_policy={policy!r}. "
        "Supported policies: none, static_kv_budget (scaffold/no-op)."
    )


def prune_inner_visual_tokens(
    hidden_states: torch.Tensor,
    causal_mask: Optional[torch.Tensor],
    attentions: Optional[torch.Tensor],
    cache_position: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    dove_config: DoveConfig,
    visual_pos_masks: Optional[torch.BoolTensor] = None,
    decoder_layer=None,
    output_norm=None,
    output_head=None,
):
    bsz, seq_length, _ = hidden_states.shape
    device = hidden_states.device
    # No-op shortcut: disable inner-LLM pruning when retention ratio is >= 1.
    if float(getattr(dove_config, "llm_retention_ratio", 1.0)) >= 0.9999:
        dove_config.llm_token_length = getattr(dove_config, "visual_token_length", None)
        keep_indices = torch.arange(seq_length, device=device, dtype=torch.long)
        return hidden_states, causal_mask, position_ids, cache_position, position_embeddings, keep_indices

    # Obtain Dove arguments.
    visual_token_start_index = dove_config.visual_token_start_index
    visual_token_length = dove_config.visual_token_length
    visual_token_end_index = visual_token_start_index + visual_token_length

    retention_ratio = dove_config.llm_retention_ratio

    # Compatible to LLaVA-OneVision.
    if visual_pos_masks is None:
        visual_pos_masks = torch.zeros((bsz, seq_length), dtype=torch.bool, device=device)
        visual_pos_masks[:, visual_token_start_index:visual_token_end_index] = True
    non_visual_pos_masks = ~visual_pos_masks

    visual_features = hidden_states[visual_pos_masks, :]
    visual_global_indices = torch.where(visual_pos_masks[0])[0]
    non_visual_global_indices = torch.where(non_visual_pos_masks[0])[0]
    if visual_features.numel() == 0 or visual_global_indices.numel() == 0:
        return hidden_states, causal_mask, position_ids, cache_position, position_embeddings, torch.arange(seq_length, device=device)

    strict_layer_average_budget = bool(getattr(dove_config, "strict_token_budget", False))
    if strict_layer_average_budget:
        num_retained_tokens = int(
            math.floor(visual_token_length * retention_ratio + 1e-9)
        )
    else:
        num_retained_tokens = math.ceil(visual_token_length * retention_ratio)
    num_retained_tokens = min(
        max(1, num_retained_tokens),
        int(visual_global_indices.numel()),
    )
    if strict_layer_average_budget and str(
        getattr(dove_config, "_backbone", "")
    ).strip().lower() == "llava":
        raw_patch_tokens = int(
            getattr(dove_config, "last_adapter_raw_tokens", visual_token_length)
        )
        outer_patch_tokens = int(
            getattr(dove_config, "last_adapter_output_tokens", visual_token_length)
        )
        # LLaVA appends one global newline after outer compression. It lives in
        # the visual span seen by the LLM, so strict accounting must include it.
        non_patch_visual_tokens = max(0, visual_token_length - outer_patch_tokens)
        raw_visual_tokens = raw_patch_tokens + non_patch_visual_tokens
        layers = int(getattr(dove_config, "strict_num_hidden_layers", 0))
        pruning_layer = int(getattr(dove_config, "pruning_layer", 0))
        remaining_layers = layers - pruning_layer
        if layers <= 0 or remaining_layers <= 0:
            raise ValueError(
                "strict hybrid compression requires 0 <= pruning_layer < layers"
            )
        nominal_layer_tokens = int(
            math.floor(
                raw_visual_tokens
                * float(getattr(dove_config, "retention_ratio", 0.0))
                * layers
                + 1e-9
            )
        )
        remaining_budget = nominal_layer_tokens - pruning_layer * visual_token_length
        strict_inner_target = remaining_budget // remaining_layers
        if strict_inner_target < 1:
            raise ValueError(
                "strict layer-average budget cannot retain one inner visual token: "
                f"N={raw_visual_tokens}, outer={visual_token_length}, "
                f"K={pruning_layer}, L={layers}"
            )
        num_retained_tokens = min(num_retained_tokens, strict_inner_target)
    if strict_layer_average_budget:
        dove_config.last_dove_strict_inner_target = int(num_retained_tokens)
    if attentions is None or attentions.ndim != 4:
        raise RuntimeError("DOVE inner pruning requires four-dimensional attention")
    attn = torch.mean(attentions[:, :, -1, :], dim=1)[visual_pos_masks]
    _, topk_indices = attn_based_token_selection(
        features=visual_features.unsqueeze(0),
        cls_attention=attn.unsqueeze(0),
        num_retained_tokens=num_retained_tokens,
    )
    topk_indices = topk_indices.squeeze(0)
    topk_indices = topk_indices.clamp(min=0, max=max(0, int(visual_global_indices.numel()) - 1))
    all_global_indices = [non_visual_global_indices, visual_global_indices[topk_indices]]
    keep_indices = torch.sort(torch.cat(all_global_indices).unique()).values
    keep_indices = keep_indices[keep_indices < seq_length]
    if keep_indices.numel() == 0:
        keep_indices = torch.arange(seq_length, device=device)

    # Filter
    hidden_states = hidden_states[:, keep_indices]
    # Keep RoPE positions by selecting with keep_indices, but reset cache positions to
    # contiguous range to avoid out-of-range indexing in cache update paths.
    if cache_position is None:
        cache_position = torch.arange(hidden_states.shape[1], device=device, dtype=torch.long)
    else:
        cache_position = torch.arange(hidden_states.shape[1], device=device, dtype=cache_position.dtype)
    position_ids = keep_indices.unsqueeze(0) if position_ids is None else position_ids[..., keep_indices].contiguous()
    position_embeddings = (
        position_embeddings[0][..., keep_indices, :].contiguous(),
        position_embeddings[1][..., keep_indices, :].contiguous(),
    )

    new_seq_length = hidden_states.shape[1]
    if causal_mask is not None:
        # Use index-select instead of naive truncation because keep_indices is a sparse subset.
        causal_mask = causal_mask.index_select(2, keep_indices).index_select(3, keep_indices)
    # Update dove config.
    retained_visual_tokens = num_retained_tokens
    dove_config.llm_token_length = retained_visual_tokens
    dove_config.visual_token_length = retained_visual_tokens
    return hidden_states, causal_mask, position_ids, cache_position, position_embeddings, keep_indices
