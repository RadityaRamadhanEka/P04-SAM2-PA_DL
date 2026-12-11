"""Prompt selection for the P04 SAM 2 image segmentation experiment."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from src.eval_metrics import (
    PolicyConfig,
    should_keep_m1,
    should_trigger_refinement,
)


EROSION_KERNEL_SIZE: int = 3
Mode = Literal[
    "1pt",
    "bestmask_2pt",
    "consensus_2pt",
    "deepest_intersection_2pt",
    "diff_region_2pt",
]
MODES = (
    "1pt",
    "bestmask_2pt",
    "consensus_2pt",
    "deepest_intersection_2pt",
    "diff_region_2pt",
)
Point = tuple[int, int]


@dataclass(frozen=True)
class InitialPrediction:
    """Two highest-scoring 1-point masks along with their scores and agreement."""

    m1: np.ndarray
    m2: np.ndarray
    score_m1: float
    score_m2: float
    iou_m1_m2: float

    @property
    def area_m1(self) -> int:
        return int(np.count_nonzero(self.m1))

    @property
    def area_m2(self) -> int:
        return int(np.count_nonzero(self.m2))

    @property
    def score_diff(self) -> float:
        return float(self.score_m1 - self.score_m2)

    @property
    def larger_mask(self) -> str:
        a1 = self.area_m1
        a2 = self.area_m2
        if a1 > a2:
            return "M1"
        if a2 > a1:
            return "M2"
        return "equal"

    @property
    def area_ratio_m1_m2(self) -> float:
        return float(self.area_m1 / max(1, self.area_m2))


@dataclass(frozen=True)
class PromptResult:
    """Outcome of applying a prompt-refinement mode to an initial prediction."""

    mask: np.ndarray
    p2: Point | None = None
    eroded_region: np.ndarray | None = None
    triggered: bool = False
    fallback_empty: bool = False
    score_2pt: float | None = None
    iou_m1_2pt: float | None = None
    kept_m1: bool = False
    point_source: str | None = None

    @property
    def n_human_clicks(self) -> int:
        return 1

    @property
    def n_auto_points(self) -> int:
        return 0 if self.p2 is None else 1

    @property
    def n_points(self) -> int:
        return 1 if self.p2 is None else 2

    @property
    def n_model_calls(self) -> int:
        # Fallback when no valid p2 is chosen reuses M1 without a second decoder call.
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


def _select_deepest_point(
    region: np.ndarray,
    origin: Point,
    min_origin_sep: int = 2,
) -> Point | None:
    """Pick the deepest interior pixel (via Euclidean distance transform) distinct from origin."""
    if not region.any():
        return None
    padded = np.pad(region.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.nonzero(region)
    if not xs.size:
        return None

    ox, oy = origin
    dist_vals = dist[ys, xs]
    sep_sq = (xs - ox) ** 2 + (ys - oy) ** 2
    for threshold_sq in (min_origin_sep**2, 1):
        valid = sep_sq >= threshold_sq
        if valid.any():
            valid_idx = np.flatnonzero(valid)
            best_local = int(np.argmax(dist_vals[valid_idx]))
            chosen = int(valid_idx[best_local])
            return (int(xs[chosen]), int(ys[chosen]))
    return None


def _select_diff_region_point(
    initial: InitialPrediction,
    origin: Point,
    erosion_kernel_size: int,
    policy: PolicyConfig,
) -> tuple[Point | None, np.ndarray | None, str | None]:
    """Select an interior positive point on M1 vs M2 disagreement only with enough score support."""
    diff_m1 = np.logical_and(initial.m1, np.logical_not(initial.m2))
    diff_m2 = np.logical_and(initial.m2, np.logical_not(initial.m1))
    eroded_d1 = _erode_mask(diff_m1, erosion_kernel_size)
    eroded_d2 = _erode_mask(diff_m2, erosion_kernel_size)

    area_d1 = int(np.count_nonzero(eroded_d1))
    area_d2 = int(np.count_nonzero(eroded_d2))
    m1_ok = (initial.score_m1 >= policy.min_diff_score) and (area_d1 >= policy.min_diff_area)
    m2_ok = (
        (initial.score_m2 >= policy.min_diff_score)
        and (abs(initial.score_diff) <= policy.max_diff_score_gap)
        and (area_d2 >= policy.min_diff_area)
    )

    if m2_ok and (not m1_ok or area_d2 >= area_d1):
        chosen_region = eroded_d2
        source = "diff_m2_minus_m1"
    elif m1_ok:
        chosen_region = eroded_d1
        source = "diff_m1_minus_m2"
    else:
        return None, np.logical_or(eroded_d1, eroded_d2), None

    p2 = _select_deepest_point(chosen_region, origin=origin)
    return p2, chosen_region, (source if p2 is not None else None)


def _select_point_for_mode(
    initial: InitialPrediction,
    origin: Point,
    mode: Mode,
    erosion_kernel_size: int,
    policy: PolicyConfig,
) -> tuple[Point | None, np.ndarray | None, str | None]:
    """Decision 2: choose second-point candidate location and diagnostic region."""
    if mode == "bestmask_2pt":
        eroded = _erode_mask(initial.m1, erosion_kernel_size)
        p2 = _select_farthest_point(eroded, origin)
        return p2, eroded, ("M1" if p2 is not None else None)

    if mode == "consensus_2pt":
        eroded = _erode_mask(np.logical_and(initial.m1, initial.m2), erosion_kernel_size)
        p2 = _select_farthest_point(eroded, origin)
        return p2, eroded, ("intersection_farthest" if p2 is not None else None)

    if mode == "deepest_intersection_2pt":
        intersection = np.logical_and(initial.m1, initial.m2)
        eroded = _erode_mask(intersection, erosion_kernel_size)
        p2 = _select_deepest_point(intersection, origin=origin)
        region_for_vis = eroded if eroded.any() else intersection
        return p2, region_for_vis, ("intersection_deepest" if p2 is not None else None)

    if mode == "diff_region_2pt":
        return _select_diff_region_point(initial, origin, erosion_kernel_size, policy)

    raise ValueError(f"Mode {mode!r} does not define a second-point candidate region.")


def refine_prediction(
    predictor,
    initial: InitialPrediction,
    p1: Point,
    mode: Mode,
    iou_threshold: float = 0.6,
    erosion_kernel_size: int = EROSION_KERNEL_SIZE,
    policy: PolicyConfig | None = None,
    force_trigger: bool = False,
) -> PromptResult:
    """Run one refinement mode across separated trigger, point-selection, and M1-retention decisions."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}. Expected one of {MODES}.")
    if erosion_kernel_size < 0:
        raise ValueError("erosion_kernel_size must be non-negative.")

    active_policy = policy if policy is not None else PolicyConfig(iou_threshold=iou_threshold)

    if mode == "1pt":
        return PromptResult(mask=initial.m1, triggered=False, fallback_empty=False)

    # Decision 1: should we spend a second decoder call?
    if not should_trigger_refinement(
        iou_m1_m2=initial.iou_m1_m2,
        score_m1=initial.score_m1,
        score_m2=initial.score_m2,
        policy=active_policy,
        force_trigger=force_trigger,
    ):
        return PromptResult(mask=initial.m1, triggered=False, fallback_empty=False)

    # Decision 2: select candidate p2 for the active strategy.
    p2, region, point_source = _select_point_for_mode(
        initial=initial,
        origin=p1,
        mode=mode,
        erosion_kernel_size=erosion_kernel_size,
        policy=active_policy,
    )
    if p2 is None:
        return PromptResult(
            mask=initial.m1,
            eroded_region=region,
            triggered=True,
            fallback_empty=True,
        )

    # Decision 3: evaluate 2-point output and optionally keep M1 if mask diverges without score gain.
    masks, scores = _ranked_masks(predictor, [p1, p2])
    new_mask = masks[0]
    score_2pt = float(scores[0])
    iou_m1_2pt = mask_iou(initial.m1, new_mask)
    kept_m1 = should_keep_m1(iou_m1_2pt, initial.score_m1, score_2pt, active_policy)
    final_mask = initial.m1 if kept_m1 else new_mask

    return PromptResult(
        mask=final_mask,
        p2=p2,
        eroded_region=region,
        triggered=True,
        fallback_empty=False,
        score_2pt=score_2pt,
        iou_m1_2pt=iou_m1_2pt,
        kept_m1=kept_m1,
        point_source=point_source,
    )
