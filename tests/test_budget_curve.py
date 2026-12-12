"""Regression checks for budget replay and paired BALD-SAM imports."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.budget_curve import evaluate_budget_curve, summarize_bald_comparison
from src.eval_metrics import PolicyConfig


def record():
    row = dict(image_id="11", ann_id="22", p1_x="10", p1_y="15", iou_m1_m2="0.40",
               score_m1="0.60", score_m2="0.55", embedding_ms_share="10")
    for label, iou, points, refine, kept in [
        ("baseline", 0.5, 1, 0, False), ("ablation", 0.4, 2, 4, False),
        ("diff_region", 0.5, 2, 5, True),
    ]:
        values = dict(iou=iou, n_points=points, n_model_calls=points, n_human_clicks=1,
                      n_auto_points=points - 1, fallback_empty=False, kept_m1=kept,
                      refine_ms=refine, total_prompt_ms=3 + refine)
        row.update({f"{field}_{label}": str(value) for field, value in values.items()})
    return row


class BudgetCurveTest(unittest.TestCase):
    def test_trigger_replay_preserves_guarded_calls(self):
        modes = {"1pt": "baseline", "bestmask_2pt": "ablation", "diff_region_2pt": "diff_region"}
        summary, _ = evaluate_budget_curve([record()], modes, PolicyConfig(),
                                            thresholds=((0.2, None), (0.6, 0.2)), n_boot=4)
        result = {(row["budget_point"], row["mode"]): row for row in summary}
        self.assertEqual(result[1, "bestmask_2pt"]["mean_decoder_calls"], 1)
        self.assertEqual(result[1, "bestmask_2pt"]["miou"], 0.5)
        self.assertEqual(result[2, "bestmask_2pt"]["prop_drop_ge_010"], 1)
        self.assertEqual(result[2, "diff_region_2pt"]["n_kept_m1"], 1)
        self.assertEqual(result[2, "diff_region_2pt"]["mean_decoder_calls"], 2)

    def test_bald_requires_matching_initial_prompt(self):
        fields = ("budget_id", "image_id", "ann_id", "p1_x", "p1_y", "iou",
                  "auto_extra_points", "decoder_calls")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bald.csv"
            for p1 in (10, 99):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(fields)
                    writer.writerow(("default", 11, 22, p1, 15, 0.7, 1, 2))
                if p1 == 10:
                    summary, _ = summarize_bald_comparison([record()], path, n_boot=4)
                    self.assertEqual(summary[0]["mode"], "BALD-SAM")
                    self.assertEqual(summary[0]["mean_decoder_calls"], 2)
                    self.assertIsNone(summary[0]["mean_prompt_ms"])
                else:
                    with self.assertRaisesRegex(ValueError, "Unexpected or duplicate"):
                        summarize_bald_comparison([record()], path, n_boot=4)
