from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DoveConfig:
    """Runtime configuration for the released DOVE model."""

    retention_ratio: float = field(default=0.01)
    expansion: float = field(default=1.30)
    pruning_layer: int = field(default=20)
    llm_retention_ratio: float = field(default=0.1923076923)
    compression_variant: str = field(default="dove")
    strict_token_budget: bool = field(default=False)

    # D-optimal evidence design. These are the paper-model constants.
    dove_budget_uses_expansion: bool = field(default=True)
    dove_query_atoms: int = field(default=8)
    dove_temporal_bins: int = field(default=12)
    dove_spatial_bins: int = field(default=3)
    dove_candidate_multiplier: float = field(default=2.5)
    dove_query_weight: float = field(default=0.18)
    dove_visual_attention_weight: float = field(default=0.28)
    dove_visual_novelty_weight: float = field(default=0.20)
    dove_visual_curvature_weight: float = field(default=0.14)
    dove_visual_event_weight: float = field(default=0.12)
    dove_visual_detail_weight: float = field(default=0.12)
    dove_visual_component_weight: float = field(default=0.14)
    dove_event_novelty_weight: float = field(default=0.34)
    dove_event_curvature_weight: float = field(default=0.28)
    dove_event_frame_weight: float = field(default=0.18)
    dove_event_detail_weight: float = field(default=0.10)
    dove_event_query_weight: float = field(default=0.10)
    dove_track_threshold: float = field(default=0.82)
    dove_spatial_penalty: float = field(default=0.08)
    dove_metric_dim: int = field(default=96)
    dove_frame_coverage_ratio: float = field(default=1.0)
    dove_cell_coverage_ratio: float = field(default=0.50)
    dove_query_threshold: float = field(default=0.10)
    dove_query_per_atom: int = field(default=1)
    dove_structural_weight: float = field(default=0.32)
    dove_whitening_strength: float = field(default=0.50)
    dove_quality_floor: float = field(default=0.15)
    dove_ridge: float = field(default=0.50)
    dove_swap_steps: int = field(default=6)
    dove_swap_pool: int = field(default=24)
    dove_swap_margin: float = field(default=1e-4)
    dove_fusion_alpha: float = field(default=0.12)
    dove_assignment_temperature: float = field(default=0.07)

    # Fixed production choices. They are not exposed as public switches.
    dove_certificate_budget_ratio: float = field(default=0.0, init=False)
    dove_qwen_certificate_budget_ratio: float = field(default=0.0, init=False)
    dove_selection_objective: str = field(default="d_optimal", init=False)
    dove_use_spatiotemporal_certificates: bool = field(default=True, init=False)
    dove_use_spatiotemporal_design: bool = field(default=True, init=False)
    dove_use_trajectory: bool = field(default=False, init=False)
    dove_use_query: bool = field(default=True, init=False)
    dove_use_candidate_pool: bool = field(default=True, init=False)

    # Runtime token-layout state populated by model hooks.
    visual_token_start_index: Optional[int] = field(default=None)
    visual_token_length: Optional[int] = field(default=None)
    vision_token_length: Optional[int] = field(default=None)
    llm_token_length: Optional[int] = field(default=None)
    H: Optional[int] = field(default=None)
    W: Optional[int] = field(default=None)

    # Decode policy remains a no-op unless explicitly configured.
    decode_policy: str = field(default="none")
    decode_kv_budget_ratio: float = field(default=1.0)
    decode_update_interval: int = field(default=4)
    decode_start_layer: int = field(default=0)
