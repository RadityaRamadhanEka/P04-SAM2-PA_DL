"""Apply fixed trigger configurations to recorded two-point predictions."""

from collections import defaultdict
from dataclasses import replace

from src.eval_metrics import bootstrap_by_image, load_results_rows, should_trigger_refinement, summarize_results


# Fixed before examining the test curve. The broadest setting still respects the evidence guard.
BUDGET_THRESHOLDS = ((0.20, 0.10), (0.40, 0.15), (0.60, 0.25),
                     (0.75, 0.35), (0.90, 0.50), (1.0, None))

REFINEMENT_FIELDS = (
    "iou", "n_human_clicks", "n_auto_points", "n_points", "n_model_calls",
    "fallback_empty", "kept_m1", "refine_ms", "total_prompt_ms",
)


def evaluate_budget_curve(records, mode_labels, frozen_policy, thresholds=BUDGET_THRESHOLDS,
                          *, n_boot=2000, seed=42):
    """Reuse real guarded p2 predictions and count only the calls each trigger would make."""
    summary, intervals = [], []
    for point, (iou_max, score_gap_max) in enumerate(thresholds, start=1):
        policy = replace(frozen_policy, iou_threshold=iou_max, score_diff_threshold=score_gap_max)
        projected = []
        for record in records:
            row = dict(record)
            trigger = should_trigger_refinement(
                float(row["iou_m1_m2"]), float(row["score_m1"]), float(row["score_m2"]), policy,
            )
            row["triggered_2pt"] = str(trigger)
            for label in mode_labels.values():
                if label == "baseline":
                    continue
                calls = int(row[f"n_model_calls_{label}"])
                fallback = row[f"fallback_empty_{label}"].lower() in {"true", "1"}
                if calls != 2 and not (calls == 1 and fallback):
                    raise ValueError(f"Missing forced refinement for ann_id={row['ann_id']}, mode={label}")
                if not trigger:
                    for field in REFINEMENT_FIELDS:
                        row[f"{field}_{label}"] = row[f"{field}_baseline"]
            projected.append(row)
        config = {"budget_point": point, "iou_threshold": iou_max, "score_diff_threshold": score_gap_max}
        summary.extend(dict(config, **item) for item in summarize_results(projected, mode_labels=mode_labels))
        intervals.extend(
            dict(config, **item) for item in
            bootstrap_by_image(projected, mode_labels=mode_labels, n_boot=n_boot, seed=seed)
        )
    return summary, intervals


def summarize_bald_comparison(records, bald_csv, *, n_boot=2000, seed=42):
    """Aggregate measured BALD-SAM runs after checking the paired samples and prompts."""
    keys = ("image_id", "ann_id", "p1_x", "p1_y")
    by_key = {tuple(row[key] for key in keys): row for row in records}
    if len(by_key) != len(records):
        raise ValueError("Duplicate sample/prompt in reference predictions.")
    groups = defaultdict(dict)
    for item in load_results_rows(bald_csv):
        key = tuple(item[field] for field in keys)
        budget_id = item["budget_id"]
        if not budget_id or key not in by_key or key in groups[budget_id]:
            raise ValueError(f"Unexpected or duplicate BALD-SAM sample: {key}, budget={budget_id!r}.")
        iou = float(item["iou"])
        n_points = int(item["auto_extra_points"])
        n_calls = int(item["decoder_calls"])
        if not (0 <= iou <= 1) or n_points < 0 or n_calls < n_points + 1:
            raise ValueError(f"Invalid IoU or call/point counts for sample {key}.")
        groups[budget_id][key] = (iou, n_points, n_calls)
    if not groups:
        raise ValueError("BALD-SAM CSV contains no measured predictions.")

    summary, intervals = [], []
    labels = {"1pt": "baseline", "BALD-SAM": "bald"}
    for budget_id, group in groups.items():
        if group.keys() != by_key.keys():
            raise ValueError(f"BALD-SAM budget {budget_id!r} does not cover the same reference samples.")
        rows = []
        for key, reference in by_key.items():
            iou, n_points, n_calls = group[key]
            rows.append(dict(reference, iou_bald=str(iou), n_points_bald=str(1 + n_points),
                             n_auto_points_bald=str(n_points), n_model_calls_bald=str(n_calls),
                             n_human_clicks_bald="1", triggered_2pt=str(n_calls > 1)))
        tags = {"budget_point": f"bald_{budget_id}", "iou_threshold": None, "score_diff_threshold": None}
        for item in summarize_results(rows, mode_labels=labels):
            if item["mode"] == "BALD-SAM":
                # The comparison input contract contains call counts only.
                item.update(mean_prompt_ms=None, mean_refine_ms=None, mean_total_ms=None)
                summary.append(dict(tags, **item))
        intervals.extend(dict(tags, **item) for item in bootstrap_by_image(
            rows, mode_labels=labels, n_boot=n_boot, seed=seed,
        ) if "BALD-SAM" in item["target"] and item["metric"] not in
            {"mean_prompt_ms", "mean_refine_ms", "mean_total_ms"})
    return summary, intervals
