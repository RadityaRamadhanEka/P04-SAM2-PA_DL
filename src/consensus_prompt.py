"""Prompt selection for the P04 SAM 2 image segmentation experiment."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


Mode = Literal["1pt", "bestmask_2pt", "consensus_2pt"]
MODES = ("1pt", "bestmask_2pt", "consensus_2pt")
Point = tuple[int, int]


@dataclass(frozen=True)
class InitialPrediction:
    m1: np.ndarray
    m2: np.ndarray
    iou_m1_m2: float


@dataclass(frozen=True)
class PromptResult:
    mask: np.ndarray
    p2: Point | None = None
    eroded_region: np.ndarray | None = None

    @property
    def n_points(self) -> int:
        return 1 if self.p2 is None else 2


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError("IoU requires two 2D masks of the same shape.")
    union = np.count_nonzero(np.logical_or(first, second))
    if not union:
        return 1.0
    return float(np.count_nonzero(np.logical_and(first, second)) / union)


def _ranked_masks(predictor, points: list[Point]) -> np.ndarray:
    masks, scores, _ = predictor.predict(
        point_coords=np.asarray(points, dtype=np.float32),
        point_labels=np.ones(len(points), dtype=np.int32),
        multimask_output=True,
    )
    order = np.argsort(-np.asarray(scores), kind="stable")
    return np.asarray(masks, dtype=bool)[order]


def predict_initial(predictor, p1: Point) -> InitialPrediction:
    """Rank the one-point masks after the caller has set the RGB image."""
    masks = _ranked_masks(predictor, [p1])
    m1, m2 = masks[:2]
    return InitialPrediction(m1, m2, mask_iou(m1, m2))


def refine_prediction(
    predictor,
    initial: InitialPrediction,
    p1: Point,
    mode: Mode,
    iou_threshold: float = 0.6,
) -> PromptResult:
    """Run a mode from the shared initial prediction and image embedding."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}. Expected one of {MODES}.")
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1.")
    if mode == "1pt" or initial.iou_m1_m2 >= iou_threshold:
        return PromptResult(initial.m1)

    region = initial.m1
    if mode == "consensus_2pt":
        region = np.logical_and(region, initial.m2)
    eroded = cv2.erode(
        region.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)

    x1, y1 = p1
    ys, xs = np.nonzero(eroded)
    distances = (xs - x1) ** 2 + (ys - y1) ** 2
    if not distances.size or distances.max() == 0:
        return PromptResult(initial.m1, eroded_region=eroded)

    # np.nonzero enumerates in row-major order, so distance ties are reproducible.
    index = int(np.argmax(distances))
    p2 = (int(xs[index]), int(ys[index]))
    final_mask = _ranked_masks(predictor, [p1, p2])[0]
    return PromptResult(final_mask, p2, eroded)
