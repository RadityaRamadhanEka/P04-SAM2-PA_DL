"""Stage 3 evaluation metrics, image-level bootstrap, and trigger audit for P04 SAM 2."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_MODE_LABELS: dict[str, str] = {
    "1pt": "baseline",
    "bestmask_2pt": "ablation",
    "consensus_2pt": "proposed",
    "deepest_intersection_2pt": "deepest",
    "diff_region_2pt": "diff_region",
}
DROP_THRESHOLD: float = 0.10
EPS: float = 1e-12


@dataclass(frozen=True)
class PolicyConfig:
    """Shared threshold configuration for the three separated refinement decisions."""

    # Decision 1: trigger second decoder call
    iou_threshold: float = 0.6
    score_diff_threshold: float | None = None
    max_score_m1: float | None = None
    # Decision 2: evidence guard for positive points on M1 vs M2 difference regions
    min_diff_score: float = 0.40
    max_diff_score_gap: float = 0.25
    min_diff_area: int = 25
    # Decision 3: retain M1 when 2nd mask diverges without convincing score gain
    min_iou_with_m1: float | None = None
    min_score_gain: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1.")
        if self.score_diff_threshold is not None and self.score_diff_threshold < 0.0:
            raise ValueError("score_diff_threshold must be non-negative.")
        if self.max_score_m1 is not None and not 0.0 <= self.max_score_m1 <= 1.0:
            raise ValueError("max_score_m1 must be between 0 and 1.")
        if self.min_diff_area < 1:
            raise ValueError("min_diff_area must be at least 1.")
        if self.max_diff_score_gap < 0.0:
            raise ValueError("max_diff_score_gap must be non-negative.")
        if self.min_iou_with_m1 is not None and not 0.0 <= self.min_iou_with_m1 <= 1.0:
            raise ValueError("min_iou_with_m1 must be between 0 and 1.")


def should_trigger_refinement(
    iou_m1_m2: float,
    score_m1: float,
    score_m2: float,
    policy: PolicyConfig,
    force_trigger: bool = False,
) -> bool:
    """Decision 1: decide whether to run a second-point refinement pass."""
    if force_trigger:
        return True
    if iou_m1_m2 >= policy.iou_threshold:
        return False
    if policy.score_diff_threshold is not None:
        if abs(score_m1 - score_m2) >= policy.score_diff_threshold:
            return False
    if policy.max_score_m1 is not None and score_m1 >= policy.max_score_m1:
        return False
    return True


def should_keep_m1(
    iou_m1_new: float,
    score_m1: float,
    score_new: float,
    policy: PolicyConfig,
) -> bool:
    """Decision 3: keep M1 when the refined mask diverges without convincing score gain."""
    if policy.min_iou_with_m1 is None or policy.min_score_gain is None:
        return False
    return (iou_m1_new < policy.min_iou_with_m1) and (
        (score_new - score_m1) < policy.min_score_gain
    )


@dataclass(frozen=True)
class ModeColumnSpec:
    """Resolved column mapping for one evaluation mode inside a results CSV."""

    mode: str
    label: str


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    return float(text)


def _parse_int(value: str | None, default: int = 0) -> int:
    if value is None:
        return default
    text = value.strip()
    if not text:
        return default
    return int(float(text))


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    text = value.strip().lower()
    if not text:
        return default
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def load_results_rows(csv_path: Path) -> list[dict[str, str]]:
    """Load per-object evaluation rows from a results CSV."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Results CSV is empty: {csv_path}")
    return rows


def resolve_modes(
    fieldnames: Sequence[str],
    mode_labels: Mapping[str, str] | None = None,
) -> list[ModeColumnSpec]:
    """Resolve active mode names and column suffixes present in a results CSV."""
    fields = set(fieldnames)
    mapping = mode_labels if mode_labels is not None else DEFAULT_MODE_LABELS
    resolved: list[ModeColumnSpec] = []
    seen_labels: set[str] = set()

    for mode, label in mapping.items():
        if f"iou_{label}" in fields:
            resolved.append(ModeColumnSpec(mode=mode, label=label))
            seen_labels.add(label)

    if mode_labels is None:
        # Auto-discover additional Stage 3 modes such as deepest_2pt, diff_2pt, or final policy.
        for field in fieldnames:
            if not field.startswith("iou_"):
                continue
            label = field[len("iou_") :]
            if label in seen_labels:
                continue
            if f"n_model_calls_{label}" in fields or f"n_points_{label}" in fields:
                resolved.append(ModeColumnSpec(mode=label, label=label))
                seen_labels.add(label)

    if not resolved:
        raise ValueError("No valid mode columns (iou_<label>) found in results CSV.")
    return resolved


def _extract_mode_row(row: Mapping[str, str], label: str) -> dict[str, Any]:
    iou = _parse_float(row.get(f"iou_{label}"))
    if iou is None:
        raise ValueError(f"Missing iou_{label} for ann_id={row.get('ann_id')}.")

    n_points = _parse_int(row.get(f"n_points_{label}"), default=1)
    n_calls = _parse_int(row.get(f"n_model_calls_{label}"), default=n_points)
    fallback_empty = _parse_bool(row.get(f"fallback_empty_{label}"), default=False)
    kept_m1 = _parse_bool(row.get(f"kept_m1_{label}"), default=False)

    human_clicks = _parse_int(row.get(f"n_human_clicks_{label}"), default=1)
    if f"n_auto_points_{label}" in row and (row.get(f"n_auto_points_{label}") or "").strip():
        auto_points = _parse_int(row.get(f"n_auto_points_{label}"), default=0)
    elif (row.get(f"p2_x_{label}") or "").strip():
        auto_points = 1
    else:
        auto_points = max(0, n_points - 1)

    refine_ms = _parse_float(row.get(f"refine_ms_{label}")) or 0.0
    total_prompt_ms = _parse_float(row.get(f"total_prompt_ms_{label}")) or 0.0
    return {
        "iou": iou,
        "n_points": n_points,
        "n_calls": n_calls,
        "human_clicks": human_clicks,
        "auto_points": auto_points,
        "fallback_empty": fallback_empty,
        "kept_m1": kept_m1,
        "refine_ms": refine_ms,
        "total_prompt_ms": total_prompt_ms,
    }


def summarize_results(
    rows: Sequence[Mapping[str, str]],
    mode_labels: Mapping[str, str] | None = None,
    baseline_label: str = "baseline",
    drop_threshold: float = DROP_THRESHOLD,
) -> list[dict[str, Any]]:
    """Compute Stage 3 summary metrics separating human clicks, auto points, and decoder calls."""
    if not rows:
        raise ValueError("Cannot summarize empty results.")
    if drop_threshold <= 0.0:
        raise ValueError("drop_threshold must be positive.")

    fieldnames = list(rows[0].keys())
    modes = resolve_modes(fieldnames, mode_labels)
    if f"iou_{baseline_label}" not in fieldnames:
        raise ValueError(f"Baseline column iou_{baseline_label} is required.")

    n_objects = len(rows)
    n_images = len({row["image_id"] for row in rows})
    triggered_flags = [_parse_bool(row.get("triggered_2pt"), default=False) for row in rows]
    n_triggered = sum(triggered_flags)
    baseline_ious = [float(row[f"iou_{baseline_label}"]) for row in rows]
    embedding_shares = [_parse_float(row.get("embedding_ms_share")) or 0.0 for row in rows]

    summary_rows: list[dict[str, Any]] = []
    for spec in modes:
        label = spec.label
        extracted = [_extract_mode_row(row, label) for row in rows]
        ious = [item["iou"] for item in extracted]
        deltas = [iou - base for iou, base in zip(ious, baseline_ious)]

        is_baseline = label == baseline_label
        n_improved = 0 if is_baseline else sum(d > EPS for d in deltas)
        n_worsened = 0 if is_baseline else sum(d < -EPS for d in deltas)
        n_drop_ge = 0 if is_baseline else sum(d <= -drop_threshold + EPS for d in deltas)
        n_gain_ge = 0 if is_baseline else sum(d >= drop_threshold - EPS for d in deltas)

        triggered_ious = [iou for iou, trig in zip(ious, triggered_flags) if trig]
        mean_prompt_ms = sum(item["total_prompt_ms"] for item in extracted) / n_objects
        mean_refine_ms = sum(item["refine_ms"] for item in extracted) / n_objects
        mean_total_ms = (
            sum(emb + item["total_prompt_ms"] for emb, item in zip(embedding_shares, extracted))
            / n_objects
        )

        summary_rows.append(
            {
                "mode": spec.mode,
                "label": label,
                "n_objects": n_objects,
                "n_images": n_images,
                "n_triggered": n_triggered,
                "trigger_rate": n_triggered / n_objects,
                "n_using_p2": sum(item["auto_points"] > 0 for item in extracted),
                "n_fallback_empty": sum(item["fallback_empty"] for item in extracted),
                "n_kept_m1": sum(item["kept_m1"] for item in extracted),
                "n_improved": n_improved,
                "n_worsened": n_worsened,
                "n_drop_ge_010": n_drop_ge,
                "prop_drop_ge_010": n_drop_ge / n_objects,
                "n_gain_ge_010": n_gain_ge,
                "prop_gain_ge_010": n_gain_ge / n_objects,
                "miou": sum(ious) / n_objects,
                "miou_triggered": (sum(triggered_ious) / len(triggered_ious)) if triggered_ious else None,
                "mean_delta_iou_vs_baseline": sum(deltas) / n_objects,
                "mean_human_clicks": sum(item["human_clicks"] for item in extracted) / n_objects,
                "mean_auto_points": sum(item["auto_points"] for item in extracted) / n_objects,
                "mean_decoder_calls": sum(item["n_calls"] for item in extracted) / n_objects,
                "mean_prompt_ms": mean_prompt_ms,
                "mean_refine_ms": mean_refine_ms,
                "mean_total_ms": mean_total_ms,
            }
        )
    return summary_rows


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute quantile of empty sequence.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _summarize_distribution(values: Sequence[float], confidence: float) -> tuple[float, float, float, float]:
    n = len(values)
    mean_val = sum(values) / n
    if n > 1:
        var = sum((v - mean_val) ** 2 for v in values) / (n - 1)
        se = math.sqrt(var)
    else:
        se = 0.0
    ordered = sorted(values)
    alpha = (1.0 - confidence) / 2.0
    return mean_val, se, _quantile(ordered, alpha), _quantile(ordered, 1.0 - alpha)


def bootstrap_by_image(
    rows: Sequence[Mapping[str, str]],
    mode_labels: Mapping[str, str] | None = None,
    baseline_label: str = "baseline",
    ablation_label: str = "ablation",
    n_boot: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
    drop_threshold: float = DROP_THRESHOLD,
) -> list[dict[str, Any]]:
    """Compute image-level cluster bootstrap confidence intervals over image_id."""
    if not rows:
        raise ValueError("Cannot bootstrap empty results.")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1.")

    fieldnames = list(rows[0].keys())
    modes = resolve_modes(fieldnames, mode_labels)
    if f"iou_{baseline_label}" not in fieldnames:
        raise ValueError(f"Baseline column iou_{baseline_label} is required.")

    # Pre-aggregate per image_id so each bootstrap draw samples clusters in O(n_images).
    clusters_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        base_iou = float(row[f"iou_{baseline_label}"])
        per_mode: dict[str, dict[str, Any]] = {}
        for spec in modes:
            item = _extract_mode_row(row, spec.label)
            delta = item["iou"] - base_iou
            item["drop_ge"] = 0 if spec.label == baseline_label else int(delta <= -drop_threshold + EPS)
            item["gain_ge"] = 0 if spec.label == baseline_label else int(delta >= drop_threshold - EPS)
            per_mode[spec.label] = item
        clusters_by_image[row["image_id"]].append(per_mode)

    image_ids = sorted(clusters_by_image.keys())
    n_images = len(image_ids)
    n_objects = len(rows)

    cluster_stats: list[dict[str, Any]] = []
    for img_id in image_ids:
        objs = clusters_by_image[img_id]
        agg: dict[str, Any] = {"n_obj": len(objs)}
        for spec in modes:
            lbl = spec.label
            agg[lbl] = (
                sum(o[lbl]["iou"] for o in objs),
                sum(o[lbl]["drop_ge"] for o in objs),
                sum(o[lbl]["gain_ge"] for o in objs),
                sum(o[lbl]["auto_points"] for o in objs),
                sum(o[lbl]["n_calls"] for o in objs),
            )
        cluster_stats.append(agg)

    def _compute_metrics(indices: Sequence[int]) -> dict[tuple[str, str], float]:
        total_obj = sum(cluster_stats[idx]["n_obj"] for idx in indices)
        out: dict[tuple[str, str], float] = {}
        for spec in modes:
            lbl = spec.label
            s_iou = 0.0
            s_drop = 0
            s_gain = 0
            s_auto = 0
            s_calls = 0
            for idx in indices:
                iou_v, drop_v, gain_v, auto_v, call_v = cluster_stats[idx][lbl]
                s_iou += iou_v
                s_drop += drop_v
                s_gain += gain_v
                s_auto += auto_v
                s_calls += call_v
            out[(spec.mode, "miou")] = s_iou / total_obj
            out[(spec.mode, "prop_drop_ge_010")] = s_drop / total_obj
            out[(spec.mode, "prop_gain_ge_010")] = s_gain / total_obj
            out[(spec.mode, "mean_auto_points")] = s_auto / total_obj
            out[(spec.mode, "mean_decoder_calls")] = s_calls / total_obj

        base_spec = next((s for s in modes if s.label == baseline_label), None)
        abl_spec = next((s for s in modes if s.label == ablation_label), None)
        for spec in modes:
            if base_spec is not None and spec.label != baseline_label:
                out[(f"{spec.mode}_vs_{base_spec.mode}", "delta_miou")] = (
                    out[(spec.mode, "miou")] - out[(base_spec.mode, "miou")]
                )
                out[(f"{spec.mode}_vs_{base_spec.mode}", "delta_prop_drop_ge_010")] = (
                    out[(spec.mode, "prop_drop_ge_010")] - out[(base_spec.mode, "prop_drop_ge_010")]
                )
                out[(f"{spec.mode}_vs_{base_spec.mode}", "delta_decoder_calls")] = (
                    out[(spec.mode, "mean_decoder_calls")] - out[(base_spec.mode, "mean_decoder_calls")]
                )
            if abl_spec is not None and spec.label not in {baseline_label, ablation_label}:
                out[(f"{spec.mode}_vs_{abl_spec.mode}", "delta_miou")] = (
                    out[(spec.mode, "miou")] - out[(abl_spec.mode, "miou")]
                )
                out[(f"{spec.mode}_vs_{abl_spec.mode}", "delta_prop_drop_ge_010")] = (
                    out[(spec.mode, "prop_drop_ge_010")] - out[(abl_spec.mode, "prop_drop_ge_010")]
                )
                out[(f"{spec.mode}_vs_{abl_spec.mode}", "delta_decoder_calls")] = (
                    out[(spec.mode, "mean_decoder_calls")] - out[(abl_spec.mode, "mean_decoder_calls")]
                )
        return out

    point_estimates = _compute_metrics(range(n_images))
    samples: dict[tuple[str, str], list[float]] = {key: [] for key in point_estimates}
    rng = random.Random(seed)
    for _ in range(n_boot):
        drawn_indices = rng.choices(range(n_images), k=n_images)
        boot_vals = _compute_metrics(drawn_indices)
        for key, value in boot_vals.items():
            samples[key].append(value)

    results: list[dict[str, Any]] = []
    for (target, metric), estimate in point_estimates.items():
        boot_mean, boot_se, ci_low, ci_high = _summarize_distribution(samples[(target, metric)], confidence)
        results.append(
            {
                "target": target,
                "metric": metric,
                "estimate": estimate,
                "boot_mean": boot_mean,
                "boot_se": boot_se,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "confidence": confidence,
                "n_boot": n_boot,
                "n_images": n_images,
                "n_objects": n_objects,
            }
        )
    return results


def evaluate_trigger_rule(
    rows: Sequence[Mapping[str, str]],
    iou_max: float = 0.6,
    score_diff_max: float | None = None,
    score_m1_max: float | None = None,
    min_iou_with_m1: float | None = None,
    min_score_gain: float | None = None,
    candidate_label: str = "proposed",
    baseline_label: str = "baseline",
    drop_threshold: float = DROP_THRESHOLD,
    require_complete_oracle: bool = True,
) -> dict[str, Any]:
    """Evaluate Decision 1 (trigger) and optional Decision 3 (M1 guard) against recorded 2pt outcomes."""
    if not rows:
        raise ValueError("Cannot evaluate trigger rule on empty rows.")

    policy = PolicyConfig(
        iou_threshold=iou_max,
        score_diff_threshold=score_diff_max,
        max_score_m1=score_m1_max,
        min_iou_with_m1=min_iou_with_m1,
        min_score_gain=min_score_gain,
    )

    n_objects = len(rows)
    n_triggered = 0
    n_kept_m1 = 0
    n_improved = 0
    n_worsened = 0
    n_drop_ge = 0
    n_gain_ge = 0
    unobserved_oracle_count = 0
    total_iou = 0.0
    total_calls = 0
    total_auto_points = 0
    base_total_iou = 0.0

    for row in rows:
        iou_m1_m2 = float(row["iou_m1_m2"])
        score_m1 = float(row["score_m1"])
        score_m2 = float(row["score_m2"])
        base_iou = float(row[f"iou_{baseline_label}"])
        base_total_iou += base_iou

        triggers = should_trigger_refinement(iou_m1_m2, score_m1, score_m2, policy)
        if not triggers:
            total_iou += base_iou
            total_calls += 1
            continue

        n_triggered += 1
        cand_calls = _parse_int(row.get(f"n_model_calls_{candidate_label}"), default=1)
        fallback_empty = _parse_bool(row.get(f"fallback_empty_{candidate_label}"), default=False)
        was_evaluated_2pt = cand_calls >= 2 or fallback_empty
        if not was_evaluated_2pt:
            unobserved_oracle_count += 1
            if require_complete_oracle:
                raise ValueError(
                    f"Rule triggered ann_id={row.get('ann_id')} (iou_m1_m2={iou_m1_m2:.4f}), "
                    f"which lacks a 2-point evaluation in the CSV. Run a full 2-point audit on Colab first."
                )
            total_iou += base_iou
            total_calls += 1
            continue

        cand_iou = float(row[f"iou_{candidate_label}"])
        has_auto_p2 = bool((row.get(f"p2_x_{candidate_label}") or "").strip()) or (cand_calls >= 2)
        score_2pt = _parse_float(row.get(f"score_2pt_{candidate_label}"))
        iou_m1_2pt = _parse_float(row.get(f"iou_m1_2pt_{candidate_label}"))
        if (
            has_auto_p2
            and score_2pt is not None
            and iou_m1_2pt is not None
            and should_keep_m1(iou_m1_2pt, score_m1, score_2pt, policy)
        ):
            cand_iou = base_iou
            n_kept_m1 += 1

        delta = cand_iou - base_iou
        total_iou += cand_iou
        total_calls += cand_calls
        total_auto_points += int(has_auto_p2)
        if delta > EPS:
            n_improved += 1
        elif delta < -EPS:
            n_worsened += 1
        if delta <= -drop_threshold + EPS:
            n_drop_ge += 1
        if delta >= drop_threshold - EPS:
            n_gain_ge += 1

    miou = total_iou / n_objects
    baseline_miou = base_total_iou / n_objects
    return {
        "candidate_label": candidate_label,
        "iou_max": iou_max,
        "score_diff_max": score_diff_max,
        "score_m1_max": score_m1_max,
        "min_iou_with_m1": min_iou_with_m1,
        "min_score_gain": min_score_gain,
        "n_objects": n_objects,
        "n_triggered": n_triggered,
        "trigger_rate": n_triggered / n_objects,
        "n_kept_m1": n_kept_m1,
        "n_improved": n_improved,
        "n_worsened": n_worsened,
        "n_drop_ge_010": n_drop_ge,
        "prop_drop_ge_010": n_drop_ge / n_objects,
        "n_gain_ge_010": n_gain_ge,
        "prop_gain_ge_010": n_gain_ge / n_objects,
        "miou": miou,
        "delta_miou_vs_baseline": miou - baseline_miou,
        "mean_human_clicks": 1.0,
        "mean_auto_points": total_auto_points / n_objects,
        "mean_decoder_calls": total_calls / n_objects,
        "unobserved_oracle_count": unobserved_oracle_count,
    }


def audit_trigger_grid(
    rows: Sequence[Mapping[str, str]],
    iou_thresholds: Sequence[float] = (0.6, 0.55, 0.5),
    score_diff_thresholds: Sequence[float | None] = (None, 0.30, 0.20, 0.15, 0.10),
    score_m1_thresholds: Sequence[float | None] = (None,),
    min_iou_with_m1_thresholds: Sequence[float | None] = (None,),
    min_score_gain_thresholds: Sequence[float | None] = (None,),
    candidate_label: str = "proposed",
    baseline_label: str = "baseline",
    require_complete_oracle: bool = True,
) -> list[dict[str, Any]]:
    """Sweep trigger and M1-retention thresholds on validation data."""
    guard_pairs: list[tuple[float | None, float | None]] = []
    for min_iou in min_iou_with_m1_thresholds:
        for min_gain in min_score_gain_thresholds:
            if (min_iou is None) != (min_gain is None):
                continue
            guard_pairs.append((min_iou, min_gain))
    if not guard_pairs:
        guard_pairs = [(None, None)]

    audit_rows: list[dict[str, Any]] = []
    for iou_max in iou_thresholds:
        for score_diff_max in score_diff_thresholds:
            for score_m1_max in score_m1_thresholds:
                for min_iou, min_gain in guard_pairs:
                    audit_rows.append(
                        evaluate_trigger_rule(
                            rows=rows,
                            iou_max=iou_max,
                            score_diff_max=score_diff_max,
                            score_m1_max=score_m1_max,
                            min_iou_with_m1=min_iou,
                            min_score_gain=min_gain,
                            candidate_label=candidate_label,
                            baseline_label=baseline_label,
                            require_complete_oracle=require_complete_oracle,
                        )
                    )
    return audit_rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute Stage 3 metrics, image-level bootstrap CIs, and trigger audit."
    )
    parser.add_argument("--results-csv", type=Path, required=True, help="Path to results_*.csv")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to save CSV outputs")
    parser.add_argument("--n-boot", type=int, default=2000, help="Number of image-level bootstrap replicates")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed")
    parser.add_argument(
        "--audit-candidate",
        type=str,
        default="proposed",
        help="Mode label to use in trigger threshold audit (e.g. proposed or ablation)",
    )
    parser.add_argument(
        "--run-trigger-audit",
        action="store_true",
        help="Also sweep trigger rules (iou_m1_m2 < tau_iou and score_m1 - score_m2 < tau_diff).",
    )
    args = parser.parse_args()

    rows = load_results_rows(args.results_csv)
    summary = summarize_results(rows)
    bootstrap = bootstrap_by_image(rows, n_boot=args.n_boot, seed=args.seed)

    payload: dict[str, Any] = {
        "summary": summary,
        "bootstrap": bootstrap,
    }

    if args.run_trigger_audit:
        audit = audit_trigger_grid(rows, candidate_label=args.audit_candidate)
        payload["trigger_audit"] = audit
    else:
        audit = []

    if args.out_dir is not None:
        _write_csv(args.out_dir / "summary_stage3.csv", summary)
        _write_csv(args.out_dir / "bootstrap_by_image.csv", bootstrap)
        if audit:
            _write_csv(args.out_dir / "trigger_audit.csv", audit)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
