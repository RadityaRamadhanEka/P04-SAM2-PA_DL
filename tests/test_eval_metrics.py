"""Unit tests for Stage 3 metrics, image-level bootstrap, and trigger audit."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from src.eval_metrics import (
    PolicyConfig,
    audit_trigger_grid,
    bootstrap_by_image,
    evaluate_trigger_rule,
    load_results_rows,
    should_keep_m1,
    should_trigger_refinement,
    summarize_results,
)


def _make_row(
    image_id: str,
    ann_id: str,
    iou_base: float,
    iou_abl: float,
    iou_prop: float,
    iou_m1_m2: float = 0.4,
    score_m1: float = 0.55,
    score_m2: float = 0.50,
    triggered: bool = True,
    calls_prop: int = 2,
    p2_x_prop: str = "100.0",
    kept_m1_prop: str = "False",
    fallback_prop: str = "False",
) -> dict[str, str]:
    calls_abl = 2 if triggered else 1
    p2_abl = "120.0" if triggered else ""
    return {
        "image_id": image_id,
        "ann_id": ann_id,
        "score_m1": str(score_m1),
        "score_m2": str(score_m2),
        "iou_m1_m2": str(iou_m1_m2),
        "triggered_2pt": str(triggered),
        "embedding_ms_share": "60.0",
        "initial_prompt_ms": "10.0",
        "iou_baseline": str(iou_base),
        "n_points_baseline": "1",
        "n_model_calls_baseline": "1",
        "fallback_empty_baseline": "False",
        "refine_ms_baseline": "0.0",
        "total_prompt_ms_baseline": "10.0",
        "p2_x_baseline": "",
        "iou_ablation": str(iou_abl),
        "n_points_ablation": "2" if triggered else "1",
        "n_model_calls_ablation": str(calls_abl),
        "fallback_empty_ablation": "False",
        "refine_ms_ablation": "6.0" if triggered else "0.0",
        "total_prompt_ms_ablation": "16.0" if triggered else "10.0",
        "p2_x_ablation": p2_abl,
        "iou_proposed": str(iou_prop),
        "n_points_proposed": "2" if p2_x_prop else "1",
        "n_model_calls_proposed": str(calls_prop),
        "fallback_empty_proposed": fallback_prop,
        "kept_m1_proposed": kept_m1_prop,
        "refine_ms_proposed": "6.0" if calls_prop == 2 else "0.0",
        "total_prompt_ms_proposed": "16.0" if calls_prop == 2 else "10.0",
        "p2_x_proposed": p2_x_prop,
    }


class TestEvalMetrics(unittest.TestCase):
    def test_summarize_separates_clicks_points_calls_and_handles_drop_boundary(self) -> None:
        # 0.5 - 0.6 in IEEE-754 is -0.09999999999999998; must still count as drop >= 0.10.
        rows = [
            _make_row("img1", "1", 0.6, 0.5, 0.5, calls_prop=2, p2_x_prop="50", kept_m1_prop="False"),
            _make_row("img1", "2", 0.4, 0.3, 0.7, calls_prop=2, p2_x_prop="60", kept_m1_prop="False"),
            _make_row("img2", "3", 0.9, 0.7, 0.9, calls_prop=2, p2_x_prop="70", kept_m1_prop="True"),
            _make_row("img3", "4", 0.8, 0.8, 0.8, triggered=False, calls_prop=1, p2_x_prop=""),
        ]
        summary = {item["label"]: item for item in summarize_results(rows)}

        base = summary["baseline"]
        self.assertAlmostEqual(base["mean_human_clicks"], 1.0)
        self.assertAlmostEqual(base["mean_auto_points"], 0.0)
        self.assertAlmostEqual(base["mean_decoder_calls"], 1.0)
        self.assertEqual(base["n_drop_ge_010"], 0)

        prop = summary["proposed"]
        self.assertEqual(prop["n_objects"], 4)
        self.assertEqual(prop["n_images"], 3)
        self.assertEqual(prop["n_drop_ge_010"], 1)
        self.assertEqual(prop["n_gain_ge_010"], 1)
        self.assertEqual(prop["n_kept_m1"], 1)
        self.assertAlmostEqual(prop["prop_drop_ge_010"], 0.25)
        self.assertAlmostEqual(prop["mean_human_clicks"], 1.0)
        self.assertAlmostEqual(prop["mean_auto_points"], 0.75)
        self.assertAlmostEqual(prop["mean_decoder_calls"], 1.75)

        abl = summary["ablation"]
        self.assertEqual(abl["n_drop_ge_010"], 3)

    def test_bootstrap_by_image_preserves_cluster_structure(self) -> None:
        # Image clusters: img1 has 2 objects, img2 has 1 object; bootstrap draws 2 clusters per replicate.
        rows = [
            _make_row("img1", "1", 0.5, 0.5, 0.8),
            _make_row("img1", "2", 0.5, 0.5, 0.8),
            _make_row("img2", "3", 0.8, 0.6, 0.8, triggered=False, calls_prop=1, p2_x_prop=""),
        ]
        boot = bootstrap_by_image(rows, n_boot=500, seed=123)
        by_key = {(item["target"], item["metric"]): item for item in boot}

        prop_miou = by_key[("consensus_2pt", "miou")]
        self.assertEqual(prop_miou["n_images"], 2)
        self.assertEqual(prop_miou["n_objects"], 3)
        self.assertAlmostEqual(prop_miou["estimate"], 0.8)
        # Since every cluster has mean proposed IoU == 0.8, CI collapses cleanly to 0.8.
        self.assertAlmostEqual(prop_miou["ci_low"], 0.8)
        self.assertAlmostEqual(prop_miou["ci_high"], 0.8)

        diff = by_key[("consensus_2pt_vs_1pt", "delta_miou")]
        self.assertGreaterEqual(diff["ci_low"], 0.0)
        self.assertGreaterEqual(diff["ci_high"], diff["ci_low"])

    def test_trigger_rule_audit_and_missing_oracle_guard(self) -> None:
        rows = [
            _make_row("img1", "1", 0.7, 0.5, 0.5, iou_m1_m2=0.1, score_m1=0.75, score_m2=0.20),
            _make_row("img1", "2", 0.3, 0.8, 0.8, iou_m1_m2=0.4, score_m1=0.50, score_m2=0.45),
            _make_row(
                "img2",
                "3",
                0.85,
                0.85,
                0.85,
                iou_m1_m2=0.75,
                score_m1=0.90,
                score_m2=0.80,
                triggered=False,
                calls_prop=1,
                p2_x_prop="",
            ),
        ]

        # Strict subset of iou_m1_m2 < 0.6 + score_diff < 0.25 avoids the bad call on object 1.
        res = evaluate_trigger_rule(rows, iou_max=0.6, score_diff_max=0.25)
        self.assertEqual(res["n_triggered"], 1)
        self.assertEqual(res["n_drop_ge_010"], 0)
        self.assertAlmostEqual(res["miou"], (0.7 + 0.8 + 0.85) / 3.0)
        self.assertTrue(math.isclose(res["mean_decoder_calls"], 4.0 / 3.0))

        # Requesting iou_max=0.8 triggers object 3 which was not run in 2pt mode -> must fail fast.
        with self.assertRaises(ValueError):
            evaluate_trigger_rule(rows, iou_max=0.8, require_complete_oracle=True)

        # Fallback empty row with 1 call counts as evaluated without raising ValueError.
        rows_with_fallback = list(rows) + [
            _make_row(
                "img3",
                "4",
                0.65,
                0.65,
                0.65,
                iou_m1_m2=0.3,
                score_m1=0.52,
                score_m2=0.49,
                triggered=True,
                calls_prop=1,
                p2_x_prop="",
                fallback_prop="True",
            )
        ]
        grid = audit_trigger_grid(
            rows_with_fallback,
            iou_thresholds=(0.6,),
            score_diff_thresholds=(None, 0.20),
        )
        self.assertEqual(len(grid), 2)
        self.assertEqual(grid[1]["unobserved_oracle_count"], 0)

    def test_real_stage2_validation_csv_runs_cleanly(self) -> None:
        csv_path = Path(__file__).resolve().parents[1] / "results" / "validation" / "results_val.csv"
        rows = load_results_rows(csv_path)
        summary = {item["label"]: item for item in summarize_results(rows)}

        self.assertEqual(summary["baseline"]["n_objects"], 100)
        self.assertEqual(summary["baseline"]["n_images"], 39)
        self.assertAlmostEqual(summary["proposed"]["miou"], 0.6498140480245381, places=9)
        self.assertEqual(summary["proposed"]["n_drop_ge_010"], 6)
        self.assertEqual(summary["ablation"]["n_drop_ge_010"], 6)
        self.assertAlmostEqual(summary["proposed"]["mean_human_clicks"], 1.0)
        self.assertAlmostEqual(summary["proposed"]["mean_auto_points"], 0.48)
        self.assertAlmostEqual(summary["proposed"]["mean_decoder_calls"], 1.48)

        boot = bootstrap_by_image(rows, n_boot=300, seed=42)
        self.assertTrue(len(boot) > 0)

    def test_policy_decisions_and_decision3_audit(self) -> None:
        policy = PolicyConfig(
            iou_threshold=0.6,
            score_diff_threshold=0.25,
            min_iou_with_m1=0.65,
            min_score_gain=0.05,
        )
        self.assertTrue(should_trigger_refinement(0.45, 0.55, 0.45, policy))
        self.assertFalse(should_trigger_refinement(0.45, 0.80, 0.40, policy))
        self.assertTrue(should_trigger_refinement(0.85, 0.90, 0.88, policy, force_trigger=True))

        # Cake-like: mask diverges (0.50 < 0.65) with score gain 0.01 < 0.05 -> keep M1.
        self.assertTrue(should_keep_m1(0.50, 0.62, 0.63, policy))
        # Person-like: mask diverges (0.30 < 0.65) with score gain 0.20 >= 0.05 -> accept new mask.
        self.assertFalse(should_keep_m1(0.30, 0.51, 0.71, policy))

        cake_row = _make_row("img1", "cake", 0.92, 0.50, 0.51, iou_m1_m2=0.51, score_m1=0.62, score_m2=0.60)
        cake_row["score_2pt_proposed"] = "0.58"
        cake_row["iou_m1_2pt_proposed"] = "0.52"
        person_row = _make_row("img2", "person", 0.28, 0.29, 0.91, iou_m1_m2=0.52, score_m1=0.52, score_m2=0.45)
        person_row["score_2pt_proposed"] = "0.78"
        person_row["iou_m1_2pt_proposed"] = "0.31"

        audited = evaluate_trigger_rule(
            [cake_row, person_row],
            iou_max=0.6,
            score_diff_max=0.25,
            min_iou_with_m1=0.65,
            min_score_gain=0.05,
        )
        self.assertEqual(audited["n_triggered"], 2)
        self.assertEqual(audited["n_kept_m1"], 1)
        self.assertEqual(audited["n_drop_ge_010"], 0)
        self.assertEqual(audited["n_gain_ge_010"], 1)
        self.assertAlmostEqual(audited["miou"], (0.92 + 0.91) / 2.0)
        self.assertAlmostEqual(audited["mean_decoder_calls"], 2.0)


if __name__ == "__main__":
    unittest.main()
