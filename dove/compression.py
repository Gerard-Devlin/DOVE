"""Public entry point for the released DOVE compression path.

The implementation fixes hard certificates and trajectory/event dynamics off
while preserving D-optimal selection, refinement, fusion, and diagnostics.
"""

from __future__ import annotations

from typing import Optional

import torch

from ._compression import _dove_compression
from .configuration_dove import DoveConfig


_MISSING = object()


def _restore_config(config: DoveConfig, name: str, previous: object) -> None:
    if previous is _MISSING:
        try:
            delattr(config, name)
        except AttributeError:
            pass
        return
    setattr(config, name, previous)


def dove_compression(
    video_features: torch.Tensor,
    cls_attention: torch.Tensor,
    dove_config: DoveConfig,
    question_features: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run released DOVE with no hard certificates or trajectory dynamics."""
    overrides = {
        # The private core uses this marker for strict token-budget rounding.
        "compression_variant": "_dove_core",
        "dove_certificate_budget_ratio": 0.0,
        "dove_use_trajectory": False,
    }
    previous = {
        name: getattr(dove_config, name, _MISSING)
        for name in overrides
    }
    try:
        for name, value in overrides.items():
            setattr(dove_config, name, value)
        return _dove_compression(
            video_features=video_features,
            cls_attention=cls_attention,
            dove_config=dove_config,
            question_features=question_features,
        )
    finally:
        for name, value in previous.items():
            _restore_config(dove_config, name, value)
