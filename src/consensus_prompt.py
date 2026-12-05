"""Prompt selection for the P04 SAM 2 image segmentation experiment."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


EROSION_KERNEL_SIZE: int = 3
Mode = Literal["1pt", "bestmask_2pt", "consensus_2pt"]
MODES = ("1pt", "bestmask_2pt", "consensus_2pt")
Point = tuple[int, int]


@dataclass(frozen=True)
class InitialPrediction:
    """Two highest-scoring 1-point masks along with their scores and agreement."""

    m1: np.ndarray
    m2: np.ndarray
    score_m1: float
    score_m2: float
    iou_m1_m2: float


@dataclass(frozen=True)
class PromptResult:
    """Outcome of applying a prompt-refinement mode to an initial prediction."""

    mask: np.ndarray
    p2: Point | None = None
    eroded_region: np.ndarray | None = None
    triggered: bool = False
    fallback_empty: bool = False

    @property
    def n_points(self) -> int:
        return 1 if self.p2 is None else 2

    @property
    def n_model_calls(self) -> int:
        # Fallback when the eroded region is empty reuses M1 without a second decoder call.
        return 1 if self.p2 is None else 2


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Compute intersection-over-union between two 2D boolean masks."""
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError("IoU requires two 2D masks of the same shape.")
    union = np.count_nonzero(np.logical_or(first, second))
    if not union:
        return 1.0
    return float(np.count_nonzero(np.logical_and(first, second)) / union)


def _ranked_masks(predictor, points: list[Point]) -> tuple[np.ndarray, np.ndarray]:
    masks, scores, _ = predictor.predict(
        point_coords=np.asarray(points, dtype=np.float32),
        point_labels=np.ones(len(points), dtype=np.int32),
        multimask_output=True,
    )
    scores_array = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores_array, kind="stable")
    return np.asarray(masks, dtype=bool)[order], scores_array[order]


def predict_initial(predictor, p1: Point) -> InitialPrediction:
    """Rank the one-point masks after the caller has set the RGB image."""
    masks, scores = _ranked_masks(predictor, [p1])
    m1, m2 = masks[:2]
    return InitialPrediction(
        m1=m1,
        m2=m2,
        score_m1=float(scores[0]),
        score_m2=float(scores[1]),
        iou_m1_m2=mask_iou(m1, m2),
    )


def _candidate_region(initial: InitialPrediction, mode: Mode) -> np.ndarray:
    if mode == "bestmask_2pt":
        return initial.m1
    if mode == "consensus_2pt":
        return np.logical_and(initial.m1, initial.m2)
    raise ValueError(f"Mode {mode!r} does not define a second-point candidate region.")


def _erode_mask(mask: np.ndarray, kernel_size: int = EROSION_KERNEL_SIZE) -> np.ndarray:
    if kernel_size <= 1:
        return mask.astype(bool, copy=True)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.erode(
        mask.astype(np.uint8),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def _select_farthest_point(region: np.ndarray, origin: Point) -> Point | None:
    ys, xs = np.nonzero(region)
    if not xs.size:
        return None
    x1, y1 = origin
    distances = (xs - x1) ** 2 + (ys - y1) ** 2
    if distances.max() == 0:
        return None
    # np.nonzero enumerates in row-major order, so distance ties are reproducible.
    index = int(np.argmax(distances))
    return (int(xs[index]), int(ys[index]))


def refine_prediction(
    predictor,
    initial: InitialPrediction,
    p1: Point,
    mode: Mode,
    iou_threshold: float = 0.6,
    erosion_kernel_size: int = EROSION_KERNEL_SIZE,
) -> PromptResult:
    """Run a mode from the shared initial prediction and image embedding."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}. Expected one of {MODES}.")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1.")
    if erosion_kernel_size < 0:
        raise ValueError("erosion_kernel_size must be non-negative.")

    if mode == "1pt" or initial.iou_m1_m2 >= iou_threshold:
        return PromptResult(mask=initial.m1, triggered=False, fallback_empty=False)

    region = _candidate_region(initial, mode)
    eroded = _erode_mask(region, erosion_kernel_size)
    p2 = _select_farthest_point(eroded, p1)
    if p2 is None:
        return PromptResult(
            mask=initial.m1,
            eroded_region=eroded,
            triggered=True,
            fallback_empty=True,
        )

    masks, _ = _ranked_masks(predictor, [p1, p2])
    return PromptResult(
        mask=masks[0],
        p2=p2,
        eroded_region=eroded,
        triggered=True,
        fallback_empty=False,
    )
