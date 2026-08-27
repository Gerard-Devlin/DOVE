from __future__ import annotations

import json
import math
import os
from typing import Any, Optional

import torch
import torch.nn.functional as F

from ._coreset import (
    DovePlan,
    _build_components as _build_components_reference,
    _build_plan,
    _cfg_float,
    _cfg_int,
    _grid_hw,
    _local_detail,
    _metric_features,
    _minmax,
    _question_atoms,
    _question_relevance,
    _rank_normalize,
    _spatial_layout,
    _temporal_signals,
    apply_dove_plan,
)
from .configuration_dove import DoveConfig


_PROFILE_ENV = "DOVE_PROFILE_PHASES"
_EXACT_OPTIMIZATION_AUDIT_ENV = "DOVE_AUDIT_EXACT_OPTIMIZATIONS"
_EXACT_CUDA_GRAPH_ENV = "DOVE_USE_EXACT_CUDA_GRAPHS"
_DOPT_GRAPH_CACHE: dict[tuple[object, ...], dict[str, object]] = {}
_FEDOROV_GRAPH_CACHE: dict[tuple[object, ...], dict[str, object]] = {}
_TRAJECTORY_GRAPH_CACHE: dict[tuple[object, ...], dict[str, object]] = {}


def _profile_enabled(features: torch.Tensor) -> bool:
    value = os.environ.get(_PROFILE_ENV, "").strip().lower()
    return features.is_cuda and value in {"1", "true", "yes", "on"}


def _exact_optimization_audit_enabled() -> bool:
    value = os.environ.get(_EXACT_OPTIMIZATION_AUDIT_ENV, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _exact_cuda_graph_enabled(tensor: torch.Tensor) -> bool:
    value = os.environ.get(_EXACT_CUDA_GRAPH_ENV, "").strip().lower()
    return tensor.is_cuda and value in {"1", "true", "yes", "on"}


def _profile_record(
    events: Optional[dict[str, tuple[torch.cuda.Event, torch.cuda.Event]]],
    name: str,
    boundary: int,
) -> None:
    """Record one phase boundary without synchronizing the CUDA stream."""
    if events is None:
        return
    pair = events.get(name)
    if pair is None:
        pair = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        events[name] = pair
    pair[boundary].record()


def _cfg_bool(config: DoveConfig, name: str, default: bool) -> bool:
    value = getattr(config, name, default)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return bool(value)


def _trajectory_signals_eager(
    metric_frames: torch.Tensor,
    coords: torch.Tensor,
    spatial_penalty: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
]:
    """Measure bidirectional novelty and second-order motion."""
    spatial_distance = torch.cdist(coords.float(), coords.float(), p=2)
    frame_event, forward_novelty, matches = _temporal_signals(
        metric_frames,
        coords,
        spatial_penalty,
        spatial_distance,
    )
    frame_count, tokens_per_frame, _ = metric_frames.shape
    backward_novelty = torch.zeros_like(forward_novelty)
    curvature = torch.zeros_like(forward_novelty)
    next_matches: list[torch.Tensor] = []
    for frame_idx in range(frame_count - 1):
        current = metric_frames[frame_idx]
        following = metric_frames[frame_idx + 1]
        raw_similarity = current @ following.transpose(0, 1)
        match_score = (
            raw_similarity
            - float(max(0.0, spatial_penalty)) * spatial_distance
        )
        best_following = match_score.argmax(dim=1)
        token_ids = torch.arange(
            tokens_per_frame,
            device=metric_frames.device,
        )
        matched_similarity = raw_similarity[token_ids, best_following]
        backward_novelty[frame_idx] = (
            (1.0 - matched_similarity).clamp(0.0, 2.0) * 0.5
        )
        next_matches.append(best_following)

    if frame_count > 1:
        backward_novelty[-1] = forward_novelty[-1]
    for frame_idx in range(1, frame_count - 1):
        previous_indices = matches[frame_idx - 1][0]
        following_indices = next_matches[frame_idx]
        current = metric_frames[frame_idx]
        incoming = current - metric_frames[frame_idx - 1][previous_indices]
        outgoing = metric_frames[frame_idx + 1][following_indices] - current
        direction_change = 1.0 - F.cosine_similarity(
            incoming,
            outgoing,
            dim=-1,
            eps=1e-6,
        )
        motion_gate = torch.sqrt(
            incoming.norm(dim=-1) * outgoing.norm(dim=-1)
        ).clamp(0.0, 1.0)
        curvature[frame_idx] = (
            direction_change.clamp(0.0, 2.0) * 0.5 * motion_gate
        )

    novelty = _minmax(
        0.5 * forward_novelty + 0.5 * backward_novelty,
        dim=-1,
    )
    curvature = _minmax(curvature, dim=-1)
    return frame_event, forward_novelty, novelty, curvature, matches


def _trajectory_signals(
    metric_frames: torch.Tensor,
    coords: torch.Tensor,
    spatial_penalty: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
]:
    """Run the V3 trajectory program eagerly or from an exact CUDA graph."""
    if not _exact_cuda_graph_enabled(metric_frames):
        return _trajectory_signals_eager(
            metric_frames,
            coords,
            spatial_penalty,
        )

    device_index = metric_frames.device.index
    key = (
        device_index,
        tuple(metric_frames.shape),
        metric_frames.dtype,
        tuple(coords.shape),
        coords.dtype,
        float(spatial_penalty),
    )
    cached = _TRAJECTORY_GRAPH_CACHE.get(key)
    if cached is None:
        static_metric = metric_frames.detach().clone()
        static_coords = coords.detach().clone()
        try:
            warmup_stream = torch.cuda.Stream(device=metric_frames.device)
            warmup_stream.wait_stream(
                torch.cuda.current_stream(metric_frames.device)
            )
            with torch.cuda.stream(warmup_stream):
                _trajectory_signals_eager(
                    static_metric,
                    static_coords,
                    spatial_penalty,
                )
            torch.cuda.current_stream(metric_frames.device).wait_stream(
                warmup_stream
            )

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_output = _trajectory_signals_eager(
                    static_metric,
                    static_coords,
                    spatial_penalty,
                )
            cached = {
                "graph": graph,
                "metric": static_metric,
                "output": static_output,
            }
            print(
                "[DOVE] captured trajectory CUDA graph "
                f"for shape={tuple(metric_frames.shape)}"
            )
        except RuntimeError as error:
            cached = {"disabled": True}
            print(
                "[DOVE] trajectory CUDA graph unavailable; "
                f"using eager path: {error}"
            )
        _TRAJECTORY_GRAPH_CACHE[key] = cached

    if bool(cached.get("disabled", False)):
        return _trajectory_signals_eager(
            metric_frames,
            coords,
            spatial_penalty,
        )

    static_metric = cached["metric"]
    assert isinstance(static_metric, torch.Tensor)
    static_metric.copy_(metric_frames)
    graph = cached["graph"]
    assert isinstance(graph, torch.cuda.CUDAGraph)
    graph.replay()
    return cached["output"]  # type: ignore[return-value]


def _component_support(
    metric_flat: torch.Tensor,
    component_ids: torch.Tensor,
    component_sizes: torch.Tensor,
    frame_ids: torch.Tensor,
    frame_count: int,
) -> torch.Tensor:
    """Reward persistent but non-static trajectories."""
    component_count = int(component_sizes.numel())
    feature_dim = int(metric_flat.shape[-1])
    sums = torch.zeros(
        (component_count, feature_dim),
        dtype=torch.float32,
        device=metric_flat.device,
    )
    sums.index_add_(0, component_ids, metric_flat.float())
    means = F.normalize(
        sums / component_sizes.float().clamp_min(1.0).unsqueeze(1),
        p=2,
        dim=-1,
        eps=1e-6,
    )
    variation_token = (
        1.0 - torch.sum(metric_flat * means[component_ids], dim=-1)
    ).clamp(0.0, 2.0) * 0.5
    variation_sum = torch.zeros(
        component_count,
        dtype=torch.float32,
        device=metric_flat.device,
    )
    variation_sum.index_add_(0, component_ids, variation_token)
    variation = variation_sum / component_sizes.float().clamp_min(1.0)

    first = torch.full(
        (component_count,),
        frame_count,
        dtype=torch.long,
        device=metric_flat.device,
    )
    last = torch.full(
        (component_count,),
        -1,
        dtype=torch.long,
        device=metric_flat.device,
    )
    first.scatter_reduce_(
        0,
        component_ids,
        frame_ids,
        reduce="amin",
        include_self=True,
    )
    last.scatter_reduce_(
        0,
        component_ids,
        frame_ids,
        reduce="amax",
        include_self=True,
    )
    span = (
        (last - first + 1).clamp_min(1).float() / max(1, frame_count)
    )
    mass = torch.log1p(component_sizes.float())
    mass = mass / mass.max().clamp_min(1e-6)
    component_score = _minmax(
        0.42 * span + 0.28 * mass + 0.30 * variation,
        dim=0,
    )
    return component_score[component_ids]


def _write_dove_diagnostics(
    config: DoveConfig,
    diagnostics: dict[str, Any],
) -> None:
    """Append scalar diagnostics without changing the DOVE selection path."""
    template = os.environ.get("DOVE_DIAGNOSTICS_JSONL", "").strip()
    if not template:
        return

    rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    path = template.replace("{rank}", rank).replace("{pid}", str(os.getpid()))
    if "{rank}" not in template and "{pid}" not in template:
        root, extension = os.path.splitext(path)
        path = f"{root}.rank{rank}{extension or '.jsonl'}"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    record = dict(diagnostics)
    record["sample_id"] = str(getattr(config, "_debug_sample_id", "unknown"))
    record["task"] = getattr(config, "_dove_task_name", None)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _effective_ratio(config: DoveConfig) -> float:
    ratio = _cfg_float(config, "retention_ratio", 0.10)
    if bool(getattr(config, "dove_budget_uses_expansion", True)):
        ratio *= _cfg_float(config, "expansion", 1.0)
    return min(1.0, max(0.0, ratio))


def _identity_plan(total_tokens: int, device: torch.device) -> DovePlan:
    indices = torch.arange(total_tokens, dtype=torch.long, device=device)
    return DovePlan(
        anchor_indices=indices,
        assignment_indices=indices.unsqueeze(1),
        assignment_weights=torch.ones((total_tokens, 1), dtype=torch.float32, device=device),
        source_mass=torch.ones(total_tokens, dtype=torch.float32, device=device),
        fusion_alpha=torch.zeros(total_tokens, dtype=torch.float32, device=device),
        raw_token_count=total_tokens,
    )


def _whiten_features(features: torch.Tensor, strength: float) -> torch.Tensor:
    """Shrinkage whitening exposes complementary directions without amplifying noise."""
    strength = min(1.0, max(0.0, float(strength)))
    centered = features.float() - features.float().mean(dim=0, keepdim=True)
    if strength <= 1e-6 or centered.shape[0] <= 1:
        return F.normalize(centered, p=2, dim=-1, eps=1e-6)

    covariance = centered.transpose(0, 1) @ centered
    covariance = covariance / float(max(1, centered.shape[0] - 1))
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    mean_eigenvalue = eigenvalues.mean().clamp_min(1e-6)
    eigenvalues = eigenvalues.clamp_min(mean_eigenvalue * 1e-4)
    # strength=0 leaves the spectrum unchanged; strength=1 fully whitens it.
    scales = torch.pow(eigenvalues / mean_eigenvalue, -0.5 * strength)
    whitened = (centered @ eigenvectors) * scales.unsqueeze(0)
    return F.normalize(
        torch.nan_to_num(whitened, nan=0.0, posinf=0.0, neginf=0.0),
        p=2,
        dim=-1,
        eps=1e-6,
    )


def _design_features(
    *,
    metric_features: torch.Tensor,
    quality: torch.Tensor,
    temporal_ids: torch.Tensor,
    spatial_ids: torch.Tensor,
    attention: torch.Tensor,
    novelty: torch.Tensor,
    curvature: torch.Tensor,
    event: torch.Tensor,
    detail: torch.Tensor,
    component_support: torch.Tensor,
    query_relevance: torch.Tensor,
    atom_weights: torch.Tensor,
    query_confidence: float,
    temporal_count: int,
    spatial_count: int,
    structural_weight: float,
    use_spatiotemporal_design: bool,
    whitening_strength: float,
    quality_floor: float,
) -> torch.Tensor:
    visual = _whiten_features(metric_features, whitening_strength)
    temporal = F.one_hot(temporal_ids, num_classes=temporal_count).float()
    spatial = F.one_hot(spatial_ids, num_classes=spatial_count).float()
    signals = torch.stack(
        [attention, novelty, curvature, event, detail, component_support],
        dim=1,
    )
    signals = F.normalize(signals, p=2, dim=-1, eps=1e-6)

    structural_weight = min(0.80, max(0.0, float(structural_weight)))
    visual_weight = max(0.20, 1.0 - structural_weight)
    query_gate = min(1.0, max(0.0, float(query_confidence)))
    query_share = 0.20 * structural_weight * query_gate if query_relevance.numel() > 0 else 0.0
    structural_remainder = max(0.0, structural_weight - query_share)
    parts = [visual * math.sqrt(visual_weight)]
    if use_spatiotemporal_design:
        parts.extend(
            [
                temporal * math.sqrt(0.45 * structural_remainder),
                spatial * math.sqrt(0.25 * structural_remainder),
                signals * math.sqrt(0.30 * structural_remainder),
            ]
        )
    else:
        # Preserve total structural mass so this ablation removes only the
        # explicit temporal/spatial coordinate axes, not their budget.
        parts.append(signals * math.sqrt(structural_remainder))
    if query_relevance.numel() > 0 and query_share > 0.0:
        query_axes = query_relevance.transpose(0, 1) * torch.sqrt(
            atom_weights.clamp_min(1e-6)
        ).unsqueeze(0)
        parts.append(query_axes * math.sqrt(query_share))

    design = F.normalize(torch.cat(parts, dim=1), p=2, dim=-1, eps=1e-6)
    quality_floor = min(1.0, max(1e-4, float(quality_floor)))
    row_mass = quality_floor + (1.0 - quality_floor) * quality.clamp(0.0, 1.0)
    return design * torch.sqrt(row_mass).unsqueeze(1)


def _evenly_spaced_ids(count: int, keep: int, device: torch.device) -> torch.Tensor:
    if keep >= count:
        return torch.arange(count, dtype=torch.long, device=device)
    if keep <= 1:
        return torch.tensor([count // 2], dtype=torch.long, device=device)
    return torch.round(torch.linspace(0, count - 1, steps=keep, device=device)).long().unique()


def _candidate_pool(
    *,
    budget: int,
    quality: torch.Tensor,
    component_ids: torch.Tensor,
    temporal_ids: torch.Tensor,
    spatial_ids: torch.Tensor,
    query_relevance: torch.Tensor,
    mandatory: list[int],
    multiplier: float,
    use_trajectory: bool = True,
) -> torch.Tensor:
    total_tokens = int(quality.numel())
    limit = min(total_tokens, max(budget, int(math.ceil(budget * max(1.0, multiplier)))))

    fast_candidates: Optional[torch.Tensor] = None
    if not mandatory:
        fast_candidates = _candidate_pool_without_certificates(
            quality=quality,
            component_ids=component_ids,
            temporal_ids=temporal_ids,
            spatial_ids=spatial_ids,
            query_relevance=query_relevance,
            limit=limit,
            use_trajectory=use_trajectory,
        )
        if not _exact_optimization_audit_enabled():
            return fast_candidates

    candidates: set[int] = set(int(token) for token in mandatory)

    def finish() -> torch.Tensor:
        reference = torch.tensor(
            sorted(candidates),
            dtype=torch.long,
            device=quality.device,
        )
        if fast_candidates is not None:
            if not torch.equal(fast_candidates, reference):
                raise RuntimeError("device candidate pool differs from the reference path")
            return fast_candidates
        return reference

    def offer(tokens: list[int]) -> None:
        for token in tokens:
            if len(candidates) >= limit:
                return
            candidates.add(int(token))

    # Expose query alternatives across time before filling with generic quality peaks.
    if query_relevance.numel() > 0:
        query_offer_tokens: list[torch.Tensor] = []
        query_offer_scores: list[torch.Tensor] = []
        for scores in query_relevance:
            for temporal_id in torch.unique(temporal_ids).tolist():
                members = torch.where(temporal_ids == int(temporal_id))[0]
                if members.numel() == 0:
                    continue
                token = members[torch.argmax(scores[members])]
                query_offer_tokens.append(token)
                query_offer_scores.append(scores[token])
        query_tokens_cpu = torch.stack(query_offer_tokens).detach().cpu().tolist()
        query_scores_cpu = torch.stack(query_offer_scores).detach().float().cpu().tolist()
        query_offers = list(zip(query_scores_cpu, query_tokens_cpu))
        query_offers.sort(key=lambda item: (-item[0], item[1]))
        offer([token for _, token in query_offers])
        if len(candidates) >= limit:
            return finish()

    # Semantic trajectory representatives make rare persistent objects eligible.
    if use_trajectory:
        quality_cpu = quality.detach().float().cpu().tolist()
        component_cpu = component_ids.detach().cpu().tolist()
        representatives: dict[int, int] = {}
        for token, component in enumerate(component_cpu):
            previous = representatives.get(component)
            if previous is None or quality_cpu[token] > quality_cpu[previous]:
                representatives[component] = token
        component_tokens = sorted(
            representatives.values(),
            key=lambda token: (-quality_cpu[token], token),
        )
        offer(component_tokens)
        if len(candidates) >= limit:
            return finish()

    # Add one strong alternative for every temporal-spatial cell.
    cell_token_tensors: list[torch.Tensor] = []
    cell_score_tensors: list[torch.Tensor] = []
    joint_cells = temporal_ids * (int(spatial_ids.max().item()) + 1) + spatial_ids
    for cell_id in torch.unique(joint_cells).tolist():
        members = torch.where(joint_cells == int(cell_id))[0]
        token = members[torch.argmax(quality[members])]
        cell_token_tensors.append(token)
        cell_score_tensors.append(quality[token])
    cell_tokens_cpu = torch.stack(cell_token_tensors).detach().cpu().tolist()
    cell_scores_cpu = torch.stack(cell_score_tensors).detach().float().cpu().tolist()
    cell_tokens = list(zip(cell_scores_cpu, cell_tokens_cpu))
    cell_tokens.sort(key=lambda item: (-item[0], item[1]))
    offer([token for _, token in cell_tokens])
    if len(candidates) >= limit:
        return finish()

    offer(torch.argsort(quality, descending=True, stable=True).detach().cpu().tolist())
    if len(candidates) < budget:
        offer(list(range(total_tokens)))
    return finish()


def _stable_score_token_order(
    scores: torch.Tensor,
    tokens: torch.Tensor,
) -> torch.Tensor:
    """Match Python's ``(-score, token)`` ordering without a CPU sync."""
    token_order = torch.argsort(tokens, stable=True)
    return token_order[
        torch.argsort(scores[token_order], descending=True, stable=True)
    ]


def _best_token_per_group(
    scores: torch.Tensor,
    groups: torch.Tensor,
    token_ids: torch.Tensor,
    token_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each group's highest-score, lowest-id token entirely on device."""
    unique_groups, inverse = torch.unique(groups, sorted=True, return_inverse=True)
    group_count = int(unique_groups.numel())
    if group_count == 0:
        return token_ids[:0], scores[:0]

    maxima = torch.full(
        (group_count,),
        float("-inf"),
        dtype=scores.dtype,
        device=scores.device,
    )
    maxima.scatter_reduce_(0, inverse, scores, reduce="amax", include_self=True)
    sentinel = int(token_count)
    eligible = torch.where(
        scores == maxima[inverse],
        token_ids,
        torch.full_like(token_ids, sentinel),
    )
    best = torch.full(
        (group_count,),
        sentinel,
        dtype=torch.long,
        device=scores.device,
    )
    best.scatter_reduce_(0, inverse, eligible, reduce="amin", include_self=True)
    valid = best != sentinel
    return best[valid], maxima[valid]


def _candidate_pool_without_certificates(
    *,
    quality: torch.Tensor,
    component_ids: torch.Tensor,
    temporal_ids: torch.Tensor,
    spatial_ids: torch.Tensor,
    query_relevance: torch.Tensor,
    limit: int,
    use_trajectory: bool,
) -> torch.Tensor:
    """Exact no-certificate offer stream without host transfers or Python sets."""
    total_tokens = int(quality.numel())
    token_ids = torch.arange(total_tokens, dtype=torch.long, device=quality.device)
    offer_streams: list[torch.Tensor] = []

    if query_relevance.numel() > 0:
        atom_count = int(query_relevance.shape[0])
        query_tokens = token_ids.unsqueeze(0).expand(atom_count, -1).reshape(-1)
        query_groups = (
            torch.arange(atom_count, device=quality.device).unsqueeze(1)
            * total_tokens
            + temporal_ids.unsqueeze(0)
        ).reshape(-1)
        best, scores = _best_token_per_group(
            query_relevance.reshape(-1),
            query_groups,
            query_tokens,
            total_tokens,
        )
        offer_streams.append(best[_stable_score_token_order(scores, best)])

    if use_trajectory:
        best, scores = _best_token_per_group(
            quality,
            component_ids,
            token_ids,
            total_tokens,
        )
        offer_streams.append(best[_stable_score_token_order(scores, best)])

    joint_cells = temporal_ids * total_tokens + spatial_ids
    best, scores = _best_token_per_group(
        quality,
        joint_cells,
        token_ids,
        total_tokens,
    )
    offer_streams.append(best[_stable_score_token_order(scores, best)])
    offer_streams.append(torch.argsort(quality, descending=True, stable=True))

    offers = torch.cat(offer_streams)
    positions = torch.arange(offers.numel(), dtype=torch.long, device=quality.device)
    first = torch.full(
        (total_tokens,),
        offers.numel(),
        dtype=torch.long,
        device=quality.device,
    )
    first.scatter_reduce_(0, offers, positions, reduce="amin", include_self=True)
    candidates = torch.argsort(first, stable=True)[:limit]
    return torch.sort(candidates).values


def _build_components_on_device(
    frame_count: int,
    tokens_per_frame: int,
    frame_event: torch.Tensor,
    matches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the same adjacent-frame components without a GPU-to-CPU round trip."""
    total_tokens = frame_count * tokens_per_frame
    device = frame_event.device
    token_ids = torch.arange(total_tokens, dtype=torch.long, device=device)
    if frame_count <= 1:
        return token_ids, torch.ones(total_tokens, dtype=torch.long, device=device)

    best_previous = torch.stack([entry[0] for entry in matches])
    mutual = torch.stack([entry[1] for entry in matches])
    similarity = torch.stack([entry[2] for entry in matches])
    cut_threshold = torch.quantile(frame_event.float(), 0.90).clamp_min(0.65)
    valid = (
        mutual
        & (similarity >= float(threshold))
        & (frame_event[1:] <= cut_threshold).unsqueeze(1)
    )

    local_ids = torch.arange(tokens_per_frame, device=device).unsqueeze(0)
    frame_offsets = (
        torch.arange(1, frame_count, device=device).unsqueeze(1)
        * tokens_per_frame
    )
    current = local_ids + frame_offsets
    previous = best_previous + frame_offsets - tokens_per_frame
    parents = token_ids.clone()
    parents[current.reshape(-1)] = torch.where(
        valid,
        previous,
        current,
    ).reshape(-1)

    # Every edge points to the immediately preceding frame, so ceil(log2(T))
    # pointer jumps are sufficient to reach the exact connected-component root.
    jumps = max(1, int(math.ceil(math.log2(max(2, frame_count)))))
    for _ in range(jumps):
        parents = parents[parents]

    sentinel = total_tokens
    minimum_member = torch.full(
        (total_tokens,),
        sentinel,
        dtype=torch.long,
        device=device,
    )
    minimum_member.scatter_reduce_(
        0,
        parents,
        token_ids,
        reduce="amin",
        include_self=True,
    )
    component_key = minimum_member[parents]
    _, component_ids = torch.unique(
        component_key,
        sorted=True,
        return_inverse=True,
    )
    component_sizes = torch.bincount(component_ids)

    if _exact_optimization_audit_enabled():
        reference_ids, reference_sizes = _build_components_reference(
            frame_count,
            tokens_per_frame,
            frame_event,
            matches,
            threshold,
        )
        if not torch.equal(component_ids.cpu(), reference_ids) or not torch.equal(
            component_sizes.cpu(),
            reference_sizes,
        ):
            raise RuntimeError("device component construction differs from the reference path")

    return component_ids, component_sizes


def _selection_logdet(
    design: torch.Tensor,
    selected: torch.Tensor,
    ridge: float,
) -> float:
    rows = design[selected].float()
    identity = torch.eye(rows.shape[1], dtype=torch.float32, device=rows.device)
    information = max(1e-4, float(ridge)) * identity + rows.transpose(0, 1) @ rows
    sign, logabsdet = torch.linalg.slogdet(information)
    return float(logabsdet.item()) if float(sign.item()) > 0.0 else float("-inf")


def _d_optimal_unconstrained_columns(
    rows: torch.Tensor,
    budget: int,
    ridge: float,
) -> torch.Tensor:
    """Original greedy updates for the no-certificate path."""
    candidate_count, design_dim = rows.shape
    inverse = torch.eye(
        design_dim,
        dtype=torch.float32,
        device=rows.device,
    ) / ridge
    leverage = rows.square().sum(dim=1) / ridge
    active = torch.ones(candidate_count, dtype=torch.bool, device=rows.device)
    columns = torch.empty(budget, dtype=torch.long, device=rows.device)

    for step in range(budget):
        score = torch.log1p(leverage.clamp_min(0.0)).masked_fill(
            ~active,
            float("-inf"),
        )
        column = torch.argmax(score)
        remaining = torch.where(active)[0]
        column = torch.where(
            torch.isfinite(score[column]),
            column,
            remaining[0],
        )

        row = rows[column]
        direction = inverse @ row
        denominator = (1.0 + torch.dot(row, direction)).clamp_min(1e-6)
        projection = rows @ direction
        leverage = (
            leverage - projection.square() / denominator
        ).clamp_min(0.0)
        inverse = inverse - torch.outer(direction, direction) / denominator
        inverse = 0.5 * (inverse + inverse.transpose(0, 1))
        active[column] = False
        leverage[column] = -1.0
        columns[step] = column
    return columns


def _d_optimal_unconstrained_columns_capturable(
    rows: torch.Tensor,
    budget: int,
    ridge: float,
) -> torch.Tensor:
    """The eager D-optimal program with a fixed-shape finite fallback."""
    candidate_count, design_dim = rows.shape
    inverse = torch.eye(
        design_dim,
        dtype=torch.float32,
        device=rows.device,
    ) / ridge
    leverage = rows.square().sum(dim=1) / ridge
    active = torch.ones(candidate_count, dtype=torch.bool, device=rows.device)
    all_columns = torch.arange(candidate_count, dtype=torch.long, device=rows.device)
    selected_columns: list[torch.Tensor] = []

    for step in range(budget):
        score = torch.log1p(leverage.clamp_min(0.0)).masked_fill(
            ~active,
            float("-inf"),
        )
        column = torch.argmax(score)
        # This is the fixed-shape equivalent of torch.where(active)[0][0].
        fallback = torch.argmax(active.to(torch.int8))
        selected_score = torch.gather(score, 0, column.reshape(1)).squeeze(0)
        column = torch.where(torch.isfinite(selected_score), column, fallback)

        row = torch.index_select(rows, 0, column.reshape(1)).squeeze(0)
        direction = inverse @ row
        denominator = (1.0 + torch.dot(row, direction)).clamp_min(1e-6)
        projection = rows @ direction
        leverage = (
            leverage - projection.square() / denominator
        ).clamp_min(0.0)
        inverse = inverse - torch.outer(direction, direction) / denominator
        inverse = 0.5 * (inverse + inverse.transpose(0, 1))
        chosen = all_columns == column
        active = active & ~chosen
        leverage = torch.where(chosen, -torch.ones_like(leverage), leverage)
        selected_columns.append(column)
    return torch.stack(selected_columns)


def _d_optimal_unconstrained_columns_graph(
    rows: torch.Tensor,
    budget: int,
    ridge: float,
) -> torch.Tensor:
    """Replay the numerically unchanged greedy loop as one CUDA launch."""
    if not _exact_cuda_graph_enabled(rows):
        return _d_optimal_unconstrained_columns(rows, budget, ridge)

    key = (
        rows.device.index,
        tuple(rows.shape),
        rows.dtype,
        int(budget),
        float(ridge),
    )
    cached = _DOPT_GRAPH_CACHE.get(key)
    if cached is None:
        static_rows = rows.detach().clone()
        warmup_stream = torch.cuda.Stream(device=rows.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(rows.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(2):
                _d_optimal_unconstrained_columns_capturable(
                    static_rows,
                    budget,
                    ridge,
                )
        torch.cuda.current_stream(rows.device).wait_stream(warmup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_columns = _d_optimal_unconstrained_columns_capturable(
                static_rows,
                budget,
                ridge,
            )
        cached = {
            "graph": graph,
            "rows": static_rows,
            "columns": static_columns,
        }
        _DOPT_GRAPH_CACHE[key] = cached
        print(
            "[DOVE] captured exact D-optimal CUDA graph "
            f"for rows={tuple(rows.shape)} budget={budget}"
        )

    static_rows = cached["rows"]
    assert isinstance(static_rows, torch.Tensor)
    static_rows.copy_(rows)
    graph = cached["graph"]
    assert isinstance(graph, torch.cuda.CUDAGraph)
    graph.replay()
    static_columns = cached["columns"]
    assert isinstance(static_columns, torch.Tensor)

    if _exact_optimization_audit_enabled():
        reference = _d_optimal_unconstrained_columns(rows, budget, ridge)
        if not torch.equal(static_columns, reference):
            raise RuntimeError("CUDA-graph D-optimal selection differs from eager reference")
    return static_columns


def _d_optimal_greedy(
    *,
    design: torch.Tensor,
    candidates: torch.Tensor,
    mandatory: list[int],
    budget: int,
    ridge: float,
) -> torch.Tensor:
    """Greedy regularized D-optimal design with exact rank-one leverage updates."""
    rows = design[candidates].float()
    candidate_count, design_dim = rows.shape
    if candidate_count < budget:
        raise RuntimeError(f"D-optimal pool has {candidate_count} candidates for budget {budget}")

    ridge = max(1e-4, float(ridge))
    if not mandatory:
        columns = _d_optimal_unconstrained_columns_graph(
            rows,
            budget,
            ridge,
        )
        return candidates[columns]

    inverse = torch.eye(design_dim, dtype=torch.float32, device=rows.device) / ridge
    leverage = rows.square().sum(dim=1) / ridge
    active = torch.ones(candidate_count, dtype=torch.bool, device=rows.device)
    selected_columns: list[int] = []

    def add(column: int) -> None:
        nonlocal inverse, leverage
        if not bool(active[column]):
            return
        row = rows[column]
        direction = inverse @ row
        denominator = (1.0 + torch.dot(row, direction)).clamp_min(1e-6)
        projection = rows @ direction
        leverage = (leverage - projection.square() / denominator).clamp_min(0.0)
        inverse = inverse - torch.outer(direction, direction) / denominator
        inverse = 0.5 * (inverse + inverse.transpose(0, 1))
        active[column] = False
        leverage[column] = -1.0
        selected_columns.append(column)

    if mandatory:
        token_to_column = {
            int(token): column
            for column, token in enumerate(candidates.detach().cpu().tolist())
        }
        for token in mandatory:
            column = token_to_column.get(int(token))
            if column is not None and len(selected_columns) < budget:
                add(column)

    remaining_steps = budget - len(selected_columns)
    greedy_columns = torch.empty(
        remaining_steps,
        dtype=torch.long,
        device=rows.device,
    )
    for step in range(remaining_steps):
        score = torch.log1p(leverage.clamp_min(0.0)).masked_fill(~active, float("-inf"))
        column = torch.argmax(score)
        remaining = torch.where(active)[0]
        column = torch.where(torch.isfinite(score[column]), column, remaining[0])

        row = rows[column]
        direction = inverse @ row
        denominator = (1.0 + torch.dot(row, direction)).clamp_min(1e-6)
        projection = rows @ direction
        leverage = (leverage - projection.square() / denominator).clamp_min(0.0)
        inverse = inverse - torch.outer(direction, direction) / denominator
        inverse = 0.5 * (inverse + inverse.transpose(0, 1))
        active[column] = False
        leverage[column] = -1.0
        greedy_columns[step] = column

    if selected_columns:
        mandatory_columns = torch.tensor(
            selected_columns,
            dtype=torch.long,
            device=rows.device,
        )
        columns = torch.cat((mandatory_columns, greedy_columns))
    else:
        columns = greedy_columns
    if int(columns.numel()) != budget:
        raise RuntimeError(f"D-optimal selector produced {len(selected_columns)} tokens for budget {budget}")
    return candidates[columns]


def _swap_refine_eager(
    *,
    selected: torch.Tensor,
    candidates: torch.Tensor,
    design: torch.Tensor,
    mandatory: list[int],
    ridge: float,
    steps: int,
    pool_size: int,
    margin: float,
) -> tuple[torch.Tensor, int, float]:
    """Fedorov-style exchanges improve log-det while preserving hard certificates."""
    steps = max(0, int(steps))
    if steps == 0 or selected.numel() == 0:
        return selected, 0, 0.0

    rows = design[candidates].float()
    ridge = max(1e-4, float(ridge))
    dimension = int(rows.shape[1])
    identity = torch.eye(dimension, dtype=torch.float32, device=rows.device)
    selected_columns = torch.searchsorted(candidates, selected).to(
        device=rows.device,
        dtype=torch.long,
    )
    mandatory_columns = torch.zeros(
        int(candidates.numel()),
        dtype=torch.bool,
        device=rows.device,
    )
    if mandatory:
        mandatory_tokens = torch.tensor(
            mandatory,
            dtype=torch.long,
            device=rows.device,
        )
        mandatory_columns[torch.searchsorted(candidates, mandatory_tokens)] = True
    swaps = 0

    for _ in range(steps):
        selected_rows = rows[selected_columns]
        information = ridge * identity + selected_rows.transpose(0, 1) @ selected_rows
        inverse = torch.linalg.inv(information)
        selected_leverage = torch.sum((selected_rows @ inverse) * selected_rows, dim=1).clamp(0.0, 1.0 - 1e-5)
        removal_loss = -torch.log1p(-selected_leverage)

        removable_positions = torch.where(~mandatory_columns[selected_columns])[0]
        if int(removable_positions.numel()) == 0:
            break
        # Match Python's (removal_loss, token_id) ordering with two stable
        # sorts, while keeping the values resident on the GPU.
        token_order = torch.argsort(
            candidates[selected_columns[removable_positions]],
            stable=True,
        )
        removable_positions = removable_positions[token_order]
        loss_order = torch.argsort(
            removal_loss[removable_positions],
            stable=True,
        )
        removable_positions = removable_positions[loss_order]
        removable_positions = removable_positions[: max(1, int(pool_size))]

        outside_mask = torch.ones(
            int(candidates.numel()),
            dtype=torch.bool,
            device=rows.device,
        )
        outside_mask[selected_columns] = False
        outside_tensor = torch.where(outside_mask)[0]
        if int(outside_tensor.numel()) == 0:
            break
        outside_rows = rows[outside_tensor]
        outside_leverage = torch.sum((outside_rows @ inverse) * outside_rows, dim=1)
        outside_order = torch.argsort(outside_leverage, descending=True, stable=True)
        outside_order = outside_order[: max(1, int(pool_size))]
        outside_tensor = outside_tensor[outside_order]
        outside_rows = rows[outside_tensor]

        local_delta_tensors: list[torch.Tensor] = []
        local_add_tensors: list[torch.Tensor] = []
        for position in removable_positions.unbind():
            removed = selected_rows[position]
            direction = inverse @ removed
            remove_denominator = (1.0 - torch.dot(removed, direction)).clamp_min(1e-5)
            inverse_without = inverse + torch.outer(direction, direction) / remove_denominator
            add_leverage = torch.sum((outside_rows @ inverse_without) * outside_rows, dim=1).clamp_min(0.0)
            delta = torch.log(remove_denominator) + torch.log1p(add_leverage)
            local = torch.argmax(delta)
            local_delta_tensors.append(delta[local])
            local_add_tensors.append(outside_tensor[local])

        local_deltas = torch.stack(local_delta_tensors)
        local_add_columns = torch.stack(local_add_tensors)
        best_local = torch.argmax(local_deltas)
        if float(local_deltas[best_local].item()) <= float(margin):
            break
        best_remove = removable_positions[best_local]
        selected_columns[best_remove] = local_add_columns[best_local]
        swaps += 1

    final_rows = rows[selected_columns]
    final_information = ridge * identity + final_rows.transpose(0, 1) @ final_rows
    sign, logabsdet = torch.linalg.slogdet(final_information)
    final_logdet = float(logabsdet.item()) if float(sign.item()) > 0.0 else float("-inf")
    return candidates[selected_columns], swaps, final_logdet


def _swap_refine_no_certificate_capturable(
    rows: torch.Tensor,
    selected_columns: torch.Tensor,
    ridge: float,
    steps: int,
    pool_size: int,
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-shape form of the original no-certificate Fedorov loop."""
    candidate_count, dimension = rows.shape
    budget = int(selected_columns.numel())
    identity = torch.eye(dimension, dtype=torch.float32, device=rows.device)
    all_columns = torch.arange(candidate_count, dtype=torch.long, device=rows.device)
    selected_columns = selected_columns.clone()
    selected_positions = torch.arange(budget, dtype=torch.long, device=rows.device)
    running = torch.ones((), dtype=torch.bool, device=rows.device)
    swaps = torch.zeros((), dtype=torch.long, device=rows.device)
    remove_limit = min(budget, max(1, int(pool_size)))
    outside_count = candidate_count - budget
    add_limit = min(outside_count, max(1, int(pool_size)))

    for _ in range(steps):
        selected_rows = torch.index_select(rows, 0, selected_columns)
        information = ridge * identity + selected_rows.transpose(0, 1) @ selected_rows
        # inv() synchronizes CUDA to check solver status, which is forbidden
        # during graph capture. inv_ex uses the same solver without that sync;
        # ridge regularization guarantees this information matrix is invertible.
        inverse, _ = torch.linalg.inv_ex(information, check_errors=False)
        selected_leverage = torch.sum(
            (selected_rows @ inverse) * selected_rows,
            dim=1,
        ).clamp(0.0, 1.0 - 1e-5)
        removal_loss = -torch.log1p(-selected_leverage)

        # candidates is sorted, so sorting selected column ids is exactly the
        # original token-id tie break used by the eager implementation.
        token_order = torch.argsort(selected_columns, stable=True)
        ordered_loss = torch.index_select(removal_loss, 0, token_order)
        removable_positions = torch.index_select(
            token_order,
            0,
            torch.argsort(ordered_loss, stable=True),
        )[:remove_limit]

        outside_mask = torch.ones(
            candidate_count,
            dtype=torch.bool,
            device=rows.device,
        )
        outside_mask = outside_mask.scatter(
            0,
            selected_columns,
            torch.zeros_like(selected_columns, dtype=torch.bool),
        )
        # Stable mask sorting yields the same ascending list as where(mask),
        # but its output shape is fixed and therefore CUDA-graph capturable.
        outside_tensor = torch.index_select(
            all_columns,
            0,
            torch.argsort(outside_mask.to(torch.int8), descending=True, stable=True),
        )[:outside_count]
        outside_rows = torch.index_select(rows, 0, outside_tensor)
        outside_leverage = torch.sum(
            (outside_rows @ inverse) * outside_rows,
            dim=1,
        )
        outside_order = torch.argsort(
            outside_leverage,
            descending=True,
            stable=True,
        )[:add_limit]
        outside_tensor = torch.index_select(outside_tensor, 0, outside_order)
        outside_rows = torch.index_select(rows, 0, outside_tensor)

        local_delta_tensors: list[torch.Tensor] = []
        local_add_tensors: list[torch.Tensor] = []
        for position in removable_positions.unbind():
            removed = torch.index_select(
                selected_rows,
                0,
                position.reshape(1),
            ).squeeze(0)
            direction = inverse @ removed
            remove_denominator = (
                1.0 - torch.dot(removed, direction)
            ).clamp_min(1e-5)
            inverse_without = (
                inverse
                + torch.outer(direction, direction) / remove_denominator
            )
            add_leverage = torch.sum(
                (outside_rows @ inverse_without) * outside_rows,
                dim=1,
            ).clamp_min(0.0)
            delta = torch.log(remove_denominator) + torch.log1p(add_leverage)
            local = torch.argmax(delta)
            local_delta_tensors.append(
                torch.gather(delta, 0, local.reshape(1)).squeeze(0)
            )
            local_add_tensors.append(
                torch.gather(outside_tensor, 0, local.reshape(1)).squeeze(0)
            )

        local_deltas = torch.stack(local_delta_tensors)
        local_add_columns = torch.stack(local_add_tensors)
        best_local = torch.argmax(local_deltas)
        best_delta = torch.gather(
            local_deltas,
            0,
            best_local.reshape(1),
        ).squeeze(0)
        improved = running & (best_delta > float(margin))
        best_remove = torch.gather(
            removable_positions,
            0,
            best_local.reshape(1),
        ).squeeze(0)
        best_add = torch.gather(
            local_add_columns,
            0,
            best_local.reshape(1),
        ).squeeze(0)
        old_column = torch.gather(
            selected_columns,
            0,
            best_remove.reshape(1),
        ).squeeze(0)
        replacement = torch.where(
            improved,
            best_add,
            old_column,
        )
        selected_columns = torch.where(
            selected_positions == best_remove,
            replacement,
            selected_columns,
        )
        swaps = swaps + improved.to(torch.long)
        running = improved

    return selected_columns, swaps


def _swap_refine(
    *,
    selected: torch.Tensor,
    candidates: torch.Tensor,
    design: torch.Tensor,
    mandatory: list[int],
    ridge: float,
    steps: int,
    pool_size: int,
    margin: float,
) -> tuple[torch.Tensor, int, float]:
    """Run the exact Fedorov program eagerly or as one static CUDA graph."""
    steps = max(0, int(steps))
    if (
        mandatory
        or steps == 0
        or selected.numel() == 0
        or not _exact_cuda_graph_enabled(design)
    ):
        return _swap_refine_eager(
            selected=selected,
            candidates=candidates,
            design=design,
            mandatory=mandatory,
            ridge=ridge,
            steps=steps,
            pool_size=pool_size,
            margin=margin,
        )

    rows = design[candidates].float()
    if int(rows.shape[0]) <= int(selected.numel()):
        return _swap_refine_eager(
            selected=selected,
            candidates=candidates,
            design=design,
            mandatory=mandatory,
            ridge=ridge,
            steps=steps,
            pool_size=pool_size,
            margin=margin,
        )
    ridge = max(1e-4, float(ridge))
    selected_columns = torch.searchsorted(candidates, selected).to(
        device=rows.device,
        dtype=torch.long,
    )
    key = (
        rows.device.index,
        tuple(rows.shape),
        rows.dtype,
        int(selected_columns.numel()),
        float(ridge),
        int(steps),
        int(pool_size),
        float(margin),
    )
    cached = _FEDOROV_GRAPH_CACHE.get(key)
    if cached is None:
        static_rows = rows.detach().clone()
        static_selected = selected_columns.detach().clone()
        warmup_stream = torch.cuda.Stream(device=rows.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(rows.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(2):
                _swap_refine_no_certificate_capturable(
                    static_rows,
                    static_selected,
                    ridge,
                    steps,
                    pool_size,
                    margin,
                )
        torch.cuda.current_stream(rows.device).wait_stream(warmup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_output = _swap_refine_no_certificate_capturable(
                static_rows,
                static_selected,
                ridge,
                steps,
                pool_size,
                margin,
            )
        cached = {
            "graph": graph,
            "rows": static_rows,
            "selected": static_selected,
            "output": static_output,
        }
        _FEDOROV_GRAPH_CACHE[key] = cached
        print(
            "[DOVE] captured exact Fedorov CUDA graph "
            f"for rows={tuple(rows.shape)} budget={selected_columns.numel()}"
        )

    static_rows = cached["rows"]
    static_selected = cached["selected"]
    assert isinstance(static_rows, torch.Tensor)
    assert isinstance(static_selected, torch.Tensor)
    static_rows.copy_(rows)
    static_selected.copy_(selected_columns)
    graph = cached["graph"]
    assert isinstance(graph, torch.cuda.CUDAGraph)
    graph.replay()
    output = cached["output"]
    assert isinstance(output, tuple)
    graph_columns, graph_swaps_tensor = output
    graph_selected = candidates[graph_columns]
    graph_swaps = int(graph_swaps_tensor.item())
    final_rows = torch.index_select(rows, 0, graph_columns)
    identity = torch.eye(
        int(rows.shape[1]),
        dtype=torch.float32,
        device=rows.device,
    )
    final_information = ridge * identity + final_rows.transpose(0, 1) @ final_rows
    graph_sign, graph_logdet_tensor = torch.linalg.slogdet(final_information)
    graph_logdet = (
        float(graph_logdet_tensor.item())
        if float(graph_sign.item()) > 0.0
        else float("-inf")
    )

    if _exact_optimization_audit_enabled():
        reference_selected, reference_swaps, reference_logdet = _swap_refine_eager(
            selected=selected,
            candidates=candidates,
            design=design,
            mandatory=mandatory,
            ridge=ridge,
            steps=steps,
            pool_size=pool_size,
            margin=margin,
        )
        if (
            not torch.equal(graph_selected, reference_selected)
            or graph_swaps != reference_swaps
            or graph_logdet != reference_logdet
        ):
            raise RuntimeError("CUDA-graph Fedorov refinement differs from eager reference")
    return graph_selected, graph_swaps, graph_logdet


def _dove_compression(
    video_features: torch.Tensor,
    cls_attention: torch.Tensor,
    dove_config: DoveConfig,
    question_features: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select a certified D-optimal visual evidence coreset under one budget."""
    phase_events: Optional[
        dict[str, tuple[torch.cuda.Event, torch.cuda.Event]]
    ] = {} if _profile_enabled(video_features) else None
    setattr(dove_config, "_dove_profile_events", phase_events)
    if video_features.ndim != 3:
        raise ValueError(f"expected video_features [T, HW, D], got {tuple(video_features.shape)}")
    frame_count, tokens_per_frame, _ = video_features.shape
    total_tokens = int(frame_count * tokens_per_frame)
    ratio = _effective_ratio(dove_config)
    strict_budget = bool(
        str(getattr(dove_config, "compression_variant", "")).strip().lower()
        == "_dove_core"
        and getattr(dove_config, "strict_token_budget", False)
    )
    budget_value = (
        math.floor(total_tokens * ratio + 1e-9)
        if strict_budget
        else round(total_tokens * ratio)
    )
    budget = max(1, min(total_tokens, int(budget_value)))
    flat_features = video_features.reshape(total_tokens, -1)
    backbone = str(
        getattr(dove_config, "_backbone", "")
    ).strip().lower()
    compression_variant = str(
        getattr(dove_config, "compression_variant", "")
    ).strip().lower()
    selection_objective = "d_optimal"
    use_trajectory = True
    use_query = True
    use_candidate_pool = True

    if budget >= total_tokens:
        plan = _identity_plan(total_tokens, video_features.device)
        output = flat_features
        candidates = total_tokens
        components = total_tokens
        mandatory: list[int] = []
        query_seeds: list[int] = []
        query_confidence = 0.0
        swaps = 0
        logdet = 0.0
    else:
        _profile_record(phase_events, "metric_layout", 0)
        metric_dim = max(32, _cfg_int(dove_config, "dove_metric_dim", 96))
        metric_flat = _metric_features(video_features, metric_dim)
        metric_frames = metric_flat.view(frame_count, tokens_per_frame, -1)
        height, width = _grid_hw(tokens_per_frame, dove_config)
        spatial_bins = max(1, _cfg_int(dove_config, "dove_spatial_bins", 3))
        coords, frame_spatial_ids = _spatial_layout(
            tokens_per_frame,
            height,
            width,
            spatial_bins,
            video_features.device,
        )
        _profile_record(phase_events, "metric_layout", 1)

        _profile_record(phase_events, "trajectory_components", 0)
        frame_event, _, novelty_2d, curvature_2d, matches = (
            _trajectory_signals(
                metric_frames,
                coords,
                _cfg_float(
                    dove_config,
                    "dove_spatial_penalty",
                    0.08,
                ),
            )
        )
        component_ids, component_sizes = _build_components_on_device(
            frame_count,
            tokens_per_frame,
            frame_event,
            matches,
            _cfg_float(
                dove_config,
                "dove_track_threshold",
                0.82,
            ),
        )
        frame_ids = torch.arange(
            frame_count,
            device=video_features.device,
        ).repeat_interleave(tokens_per_frame)
        component_value = _component_support(
            metric_flat,
            component_ids,
            component_sizes,
            frame_ids,
            frame_count,
        )
        _profile_record(phase_events, "trajectory_components", 1)

        _profile_record(phase_events, "quality_signals", 0)
        temporal_count = min(frame_count, max(1, _cfg_int(dove_config, "dove_temporal_bins", 12)))
        temporal_ids = torch.div(
            frame_ids * temporal_count,
            max(1, frame_count),
            rounding_mode="floor",
        ).clamp_max(temporal_count - 1)
        spatial_ids = frame_spatial_ids.repeat(frame_count)
        spatial_count = spatial_bins * spatial_bins

        attention = _rank_normalize(cls_attention.float()).reshape(-1)
        novelty = novelty_2d.reshape(-1)
        curvature = curvature_2d.reshape(-1)
        detail = _local_detail(video_features, height, width).reshape(-1)
        event = frame_event.repeat_interleave(tokens_per_frame)
        atoms = _question_atoms(
            question_features if use_query else None,
            max(0, _cfg_int(dove_config, "dove_query_atoms", 8)),
            metric_dim,
        ).to(video_features.device)
        query_relevance, atom_weights, query_confidence = _question_relevance(atoms, metric_flat)
        query_score = (
            (query_relevance * atom_weights.unsqueeze(1)).sum(dim=0)
            if query_relevance.numel() > 0
            else torch.zeros(total_tokens, dtype=torch.float32, device=video_features.device)
        )

        query_weight = min(
            0.30,
            max(0.0, _cfg_float(dove_config, "dove_query_weight", 0.18) * query_confidence),
        )
        visual_weights = [
            _cfg_float(dove_config, "dove_visual_attention_weight", 0.28),
            _cfg_float(dove_config, "dove_visual_novelty_weight", 0.20),
            _cfg_float(dove_config, "dove_visual_curvature_weight", 0.14),
            _cfg_float(dove_config, "dove_visual_event_weight", 0.12),
            _cfg_float(dove_config, "dove_visual_detail_weight", 0.12),
            _cfg_float(dove_config, "dove_visual_component_weight", 0.14),
        ]
        visual_weight_sum = sum(max(0.0, weight) for weight in visual_weights)
        if visual_weight_sum <= 0.0:
            raise ValueError("DOVE visual weights must have a positive sum")
        visual_weights = [max(0.0, weight) / visual_weight_sum for weight in visual_weights]
        visual_quality = _minmax(
            visual_weights[0] * attention
            + visual_weights[1] * novelty
            + visual_weights[2] * curvature
            + visual_weights[3] * event
            + visual_weights[4] * detail
            + visual_weights[5] * component_value,
            dim=0,
        )
        quality = _minmax((1.0 - query_weight) * visual_quality + query_weight * query_score, dim=0)
        event_weights = [
            _cfg_float(dove_config, "dove_event_novelty_weight", 0.34),
            _cfg_float(dove_config, "dove_event_curvature_weight", 0.28),
            _cfg_float(dove_config, "dove_event_frame_weight", 0.18),
            _cfg_float(dove_config, "dove_event_detail_weight", 0.10),
            _cfg_float(dove_config, "dove_event_query_weight", 0.10),
        ]
        event_weight_sum = sum(max(0.0, weight) for weight in event_weights)
        if event_weight_sum <= 0.0:
            raise ValueError("DOVE event weights must have a positive sum")
        event_weights = [max(0.0, weight) / event_weight_sum for weight in event_weights]
        event_score = _minmax(
            event_weights[0] * novelty
            + event_weights[1] * curvature
            + event_weights[2] * event
            + event_weights[3] * detail
            + event_weights[4] * query_score,
            dim=0,
        )
        demand_weight = 0.20 + 0.42 * quality + 0.20 * event_score + 0.18 * component_value
        demand_weight = demand_weight / demand_weight.sum().clamp_min(1e-6)
        _profile_record(phase_events, "quality_signals", 1)

        _profile_record(phase_events, "candidate_pool", 0)
        mandatory = []
        query_seeds = []
        if use_candidate_pool:
            candidate_indices = _candidate_pool(
                budget=budget,
                quality=quality,
                component_ids=component_ids,
                temporal_ids=temporal_ids,
                spatial_ids=spatial_ids,
                query_relevance=query_relevance,
                mandatory=mandatory,
                multiplier=_cfg_float(
                    dove_config,
                    "dove_candidate_multiplier",
                    2.5,
                ),
                use_trajectory=use_trajectory,
            )
        else:
            candidate_indices = torch.arange(
                total_tokens,
                dtype=torch.long,
                device=video_features.device,
            )
        _profile_record(phase_events, "candidate_pool", 1)

        _profile_record(phase_events, "design_whitening", 0)
        design = _design_features(
            metric_features=metric_flat,
            quality=quality,
            temporal_ids=temporal_ids,
            spatial_ids=spatial_ids,
            attention=attention,
            novelty=novelty,
            curvature=curvature,
            event=event,
            detail=detail,
            component_support=component_value,
            query_relevance=query_relevance,
            atom_weights=atom_weights,
            query_confidence=query_confidence,
            temporal_count=temporal_count,
            spatial_count=spatial_count,
            structural_weight=_cfg_float(dove_config, "dove_structural_weight", 0.32),
            use_spatiotemporal_design=_cfg_bool(
                dove_config,
                "dove_use_spatiotemporal_design",
                True,
            ),
            whitening_strength=_cfg_float(dove_config, "dove_whitening_strength", 0.50),
            quality_floor=_cfg_float(dove_config, "dove_quality_floor", 0.15),
        )
        design_mass = getattr(
            dove_config,
            "_dove_design_mass_multiplier",
            None,
        )
        if design_mass is not None:
            design_mass = torch.as_tensor(
                design_mass,
                dtype=torch.float32,
                device=design.device,
            ).flatten()
            if design_mass.numel() != total_tokens:
                raise ValueError(
                    "DOVE design mass must contain one value per visual token"
                )
            if not bool(torch.isfinite(design_mass).all()) or bool(
                (design_mass <= 0).any()
            ):
                raise ValueError("DOVE design mass must be finite and positive")
            design = design * design_mass.sqrt().unsqueeze(1)
        _profile_record(phase_events, "design_whitening", 1)

        ridge = _cfg_float(dove_config, "dove_ridge", 0.50)
        _profile_record(phase_events, "d_optimal", 0)
        selected = _d_optimal_greedy(
            design=design,
            candidates=candidate_indices,
            mandatory=mandatory,
            budget=budget,
            ridge=ridge,
        )
        _profile_record(phase_events, "d_optimal", 1)

        _profile_record(phase_events, "fedorov", 0)
        selected, swaps, logdet = _swap_refine(
            selected=selected,
            candidates=candidate_indices,
            design=design,
            mandatory=mandatory,
            ridge=ridge,
            steps=_cfg_int(dove_config, "dove_swap_steps", 6),
            pool_size=_cfg_int(dove_config, "dove_swap_pool", 24),
            margin=_cfg_float(dove_config, "dove_swap_margin", 1e-4),
        )
        _profile_record(phase_events, "fedorov", 1)

        _profile_record(phase_events, "fusion_plan", 0)
        selected = torch.sort(selected).values
        plan = _build_plan(
            selected=selected,
            metric_features=metric_flat,
            demand_weight=demand_weight,
            attention=attention,
            query_score=query_score,
            temporal_ids=temporal_ids,
            component_ids=component_ids,
            fusion_alpha=_cfg_float(dove_config, "dove_fusion_alpha", 0.12),
            temperature=_cfg_float(dove_config, "dove_assignment_temperature", 0.07),
        )
        _profile_record(phase_events, "fusion_plan", 1)

        _profile_record(phase_events, "fusion_apply", 0)
        output = apply_dove_plan(flat_features, plan)
        _profile_record(phase_events, "fusion_apply", 1)
        candidates = int(candidate_indices.numel())
        components = int(component_sizes.numel())
    setattr(dove_config, "_dove_plan", plan)
    dove_config.vision_token_length = int(output.shape[0])
    dove_config.visual_token_length = int(output.shape[0])
    dove_config.llm_token_length = None
    setattr(dove_config, "last_adapter_variant", "dove")
    setattr(dove_config, "last_adapter_raw_tokens", float(total_tokens))
    setattr(dove_config, "last_adapter_output_tokens", float(output.shape[0]))
    setattr(dove_config, "last_dove_target_tokens", float(budget))
    setattr(dove_config, "last_dove_candidate_tokens", float(candidates))
    setattr(dove_config, "last_dove_component_count", float(components))
    setattr(dove_config, "last_dove_query_seed_count", float(len(query_seeds)))
    setattr(dove_config, "last_dove_query_confidence", float(query_confidence))
    setattr(dove_config, "last_dove_swap_count", float(swaps))
    setattr(dove_config, "last_dove_logdet", float(logdet))
    diagnostics = {
        "identity": bool(budget >= total_tokens),
        "retention_ratio": float(
            _cfg_float(dove_config, "retention_ratio", 0.10)
        ),
        "effective_outer_ratio": float(ratio),
        "expansion": float(_cfg_float(dove_config, "expansion", 1.0)),
        "pruning_layer": int(_cfg_int(dove_config, "pruning_layer", 0)),
        "llm_retention_ratio": float(
            _cfg_float(dove_config, "llm_retention_ratio", 1.0)
        ),
        "fusion_alpha": float(
            _cfg_float(dove_config, "dove_fusion_alpha", 0.12)
        ),
        "raw_tokens": int(total_tokens),
        "target_tokens": int(budget),
        "output_tokens": int(output.shape[0]),
        "backbone": backbone,
        "candidate_count": int(candidates),
        "component_count": int(components),
        "query_seed_count": int(len(query_seeds)),
        "query_confidence": float(query_confidence),
        "swap_count": int(swaps),
        "logdet": float(logdet),
        "selection_objective": selection_objective,
        "use_trajectory": bool(use_trajectory),
        "use_query": bool(use_query),
        "use_candidate_pool": bool(use_candidate_pool),
    }
    setattr(dove_config, "last_dove_diagnostics", diagnostics)
    _write_dove_diagnostics(dove_config, diagnostics)
    return output, plan.anchor_indices
