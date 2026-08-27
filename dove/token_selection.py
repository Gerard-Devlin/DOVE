from typing import Tuple

import torch


def attn_based_token_selection(
    features: torch.Tensor,
    cls_attention: torch.Tensor,
    num_retained_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select the inner-LLM visual tokens with the original attention Top-K."""
    _, num_visual_tokens, feature_dim = features.shape
    num_retained_tokens = min(max(1, int(num_retained_tokens)), num_visual_tokens)
    topk_indices = torch.topk(
        cls_attention,
        k=num_retained_tokens,
        dim=-1,
    ).indices.sort().values
    selected_features = torch.gather(
        features,
        dim=1,
        index=topk_indices.unsqueeze(-1).expand(-1, -1, feature_dim),
    )
    return selected_features, topk_indices
