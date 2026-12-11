"""Generate deterministic COCO val2017 validation/test splits and p1 points for P04 (SAM 2)."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO


def compute_interior_point(gt_mask: np.ndarray) -> tuple[int, int]:
    """Return deterministic interior (x, y) maximizing Euclidean distance to mask boundary."""
    if gt_mask.ndim != 2 or not gt_mask.any():
        raise ValueError("gt_mask must be a non-empty 2D boolean mask.")

    padded = np.pad(gt_mask.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    if not gt_mask[y, x]:
        ys, xs = np.nonzero(gt_mask)
        y, x = int(ys[0]), int(xs[0])
    return int(x), int(y)


def _ray_march_inside(
    gt_mask: np.ndarray,
    center: tuple[int, int],
    angle: float,
) -> list[tuple[int, int]]:
    """Trace integer pixel coordinates from center along angle while staying inside gt_mask."""
    height, width = gt_mask.shape
    cx, cy = int(center[0]), int(center[1])
    dx = math.cos(angle)
    dy = math.sin(angle)
    ray: list[tuple[int, int]] = [(cx, cy)]
    max_steps = height + width
    for radius in range(1, max_steps + 1):
        x = int(round(cx + radius * dx))
        y = int(round(cy + radius * dy))
        if (x, y) == ray[-1]:
            continue
        if not (0 <= x < width and 0 <= y < height and bool(gt_mask[y, x])):
            break
        ray.append((x, y))
    return ray


def compute_offcenter_point(
    gt_mask: np.ndarray,
    center: tuple[int, int] | None = None,
    shift_ratio: float = 0.5,
    seed: int = 42,
    sample_id: int = 0,
) -> tuple[int, int]:
    """Return a deterministic off-center interior point shifted toward the mask boundary."""
    if gt_mask.ndim != 2 or not gt_mask.any():
        raise ValueError("gt_mask must be a non-empty 2D boolean mask.")
    if not 0.0 <= shift_ratio <= 1.0:
        raise ValueError("shift_ratio must be between 0 and 1.")

    cx, cy = compute_interior_point(gt_mask) if center is None else (int(center[0]), int(center[1]))
    if not (0 <= cy < gt_mask.shape[0] and 0 <= cx < gt_mask.shape[1] and bool(gt_mask[cy, cx])):
        raise ValueError(f"Center point ({cx}, {cy}) is outside gt_mask.")
    if shift_ratio == 0.0:
        return cx, cy

    base_angle = random.Random((int(seed) * 1_000_003) ^ int(sample_id)).uniform(0.0, 2.0 * math.pi)
    best_ray: list[tuple[int, int]] = [(cx, cy)]
    for k in range(8):
        candidate = _ray_march_inside(gt_mask, (cx, cy), base_angle + k * (math.pi / 4.0))
        if len(candidate) > len(best_ray):
            best_ray = candidate
        if len(candidate) >= 3:
            best_ray = candidate
            break

    max_step = len(best_ray) - 1
    if max_step <= 0:
        return cx, cy
    if max_step == 1:
        return best_ray[1]

    step = int(round(shift_ratio * max_step))
    step = max(1, min(max_step - 1, step))
    return best_ray[step]


def _collect_samples(
    coco: COCO,
    image_ids: list[int],
    grouped_anns: dict[int, list[dict]],
    categories: dict[int, str],
    target_count: int,
    max_per_image: int,
) -> tuple[list[dict], int]:
    """Collect up to target_count valid object samples sequentially across image_ids."""
    samples: list[dict] = []
    idx = 0
    while idx < len(image_ids) and len(samples) < target_count:
        img_id = image_ids[idx]
        idx += 1
        img_info = coco.imgs[img_id]
        taken = 0
        for ann in grouped_anns[img_id]:
            if taken >= max_per_image or len(samples) >= target_count:
                break
            gt_mask = coco.annToMask(ann).astype(bool)
            pixel_count = int(np.count_nonzero(gt_mask))
            if pixel_count == 0:
                continue
            p1_x, p1_y = compute_interior_point(gt_mask)
            samples.append(
                {
                    "image_id": int(img_id),
                    "ann_id": int(ann["id"]),
                    "p1_x": p1_x,
                    "p1_y": p1_y,
                    "category_id": int(ann["category_id"]),
                    "category_name": categories[int(ann["category_id"])],
                    "file_name": str(img_info["file_name"]),
                    "area": float(ann["area"]),
                    "mask_pixels": pixel_count,
                }
            )
            taken += 1
    return samples, idx


def _validate_splits(
    coco: COCO,
    val_samples: list[dict],
    test_samples: list[dict],
) -> None:
    """Verify split disjointness, uniqueness, and strict p1 containment in ground truth."""
    if not val_samples or not test_samples:
        raise RuntimeError("Both val_samples and test_samples must be non-empty.")

    val_images = {s["image_id"] for s in val_samples}
    test_images = {s["image_id"] for s in test_samples}
    if val_images & test_images:
        raise AssertionError("Data leakage detected: overlapping image_id between val and test.")

    seen_anns: set[int] = set()
    for split_name, split in (("val", val_samples), ("test", test_samples)):
        for s in split:
            ann_id = int(s["ann_id"])
            image_id = int(s["image_id"])
            if ann_id in seen_anns:
                raise AssertionError(f"Duplicate ann_id {ann_id} across splits.")
            seen_anns.add(ann_id)

            ann = coco.anns[ann_id]
            if int(ann["image_id"]) != image_id:
                raise AssertionError(f"Mismatched image_id for ann_id={ann_id} in {split_name}.")

            gt = coco.annToMask(ann).astype(bool)
            x, y = int(s["p1_x"]), int(s["p1_y"])
            if not (0 <= x < gt.shape[1] and 0 <= y < gt.shape[0] and gt[y, x]):
                raise AssertionError(f"p1=({x}, {y}) outside ground truth for ann_id={ann_id}.")


def generate_splits(
    annotations_path: Path,
    out_dir: Path,
    n_val: int = 100,
    n_test: int = 300,
    min_area: float = 1024.0,
    max_per_image: int = 3,
    seed: int = 42,
) -> dict:
    """Create and save samples_val.json, samples_test.json, and split_metadata.json."""
    coco = COCO(str(annotations_path))
    categories = {int(cat["id"]): str(cat["name"]) for cat in coco.dataset.get("categories", [])}

    grouped_anns: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.anns.values():
        if int(ann.get("iscrowd", 0)) == 0 and float(ann.get("area", 0.0)) >= min_area:
            grouped_anns[int(ann["image_id"])].append(ann)

    for img_id in grouped_anns:
        grouped_anns[img_id].sort(key=lambda a: int(a["id"]))

    eligible_image_ids = sorted(grouped_anns.keys())
    rng = random.Random(seed)
    rng.shuffle(eligible_image_ids)

    val_samples, next_idx = _collect_samples(
        coco, eligible_image_ids, grouped_anns, categories, n_val, max_per_image
    )
    test_samples, _ = _collect_samples(
        coco, eligible_image_ids[next_idx:], grouped_anns, categories, n_test, max_per_image
    )

    if len(val_samples) < n_val or len(test_samples) < n_test:
        raise RuntimeError(
            f"Insufficient eligible objects: got val={len(val_samples)}/{n_val}, "
            f"test={len(test_samples)}/{n_test}."
        )

    _validate_splits(coco, val_samples, test_samples)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples_val.json").write_text(
        json.dumps(val_samples, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "samples_test.json").write_text(
        json.dumps(test_samples, indent=2) + "\n", encoding="utf-8"
    )

    metadata = {
        "source_annotations": annotations_path.name,
        "seed": seed,
        "min_area": min_area,
        "max_per_image": max_per_image,
        "p1_method": "euclidean_distance_transform_argmax",
        "val": {
            "num_objects": len(val_samples),
            "num_images": len({s["image_id"] for s in val_samples}),
            "num_categories": len({s["category_id"] for s in val_samples}),
        },
        "test": {
            "num_objects": len(test_samples),
            "num_images": len({s["image_id"] for s in test_samples}),
            "num_categories": len({s["category_id"] for s in test_samples}),
        },
    }
    (out_dir / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def generate_offcenter_samples(
    annotations_path: Path,
    samples_path: Path,
    out_path: Path,
    shift_ratio: float = 0.5,
    seed: int = 42,
) -> dict:
    """Create an off-center p1 variant from an existing split JSON without modifying the original."""
    if not 0.0 <= shift_ratio <= 1.0:
        raise ValueError("shift_ratio must be between 0 and 1.")
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    if not samples:
        raise ValueError(f"Samples file is empty: {samples_path}")

    coco = COCO(str(annotations_path))
    shifted_samples: list[dict] = []
    shifts: list[float] = []
    for sample in samples:
        ann_id = int(sample["ann_id"])
        ann = coco.anns[ann_id]
        if int(ann["image_id"]) != int(sample["image_id"]):
            raise AssertionError(f"Mismatched image_id for ann_id={ann_id}.")
        gt_mask = coco.annToMask(ann).astype(bool)
        center = (int(sample["p1_x"]), int(sample["p1_y"]))
        off_x, off_y = compute_offcenter_point(
            gt_mask=gt_mask,
            center=center,
            shift_ratio=shift_ratio,
            seed=seed,
            sample_id=ann_id,
        )
        if not (0 <= off_x < gt_mask.shape[1] and 0 <= off_y < gt_mask.shape[0] and gt_mask[off_y, off_x]):
            raise AssertionError(f"Off-center p1=({off_x}, {off_y}) outside ground truth for ann_id={ann_id}.")
        shift_px = math.hypot(off_x - center[0], off_y - center[1])
        shifts.append(shift_px)

        updated = dict(sample)
        updated["p1_x"] = off_x
        updated["p1_y"] = off_y
        updated["p1_center_x"] = center[0]
        updated["p1_center_y"] = center[1]
        updated["p1_shift_px"] = round(shift_px, 3)
        updated["p1_shift_ratio"] = shift_ratio
        shifted_samples.append(updated)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(shifted_samples, indent=2) + "\n", encoding="utf-8")

    return {
        "source_samples": samples_path.name,
        "output_samples": out_path.name,
        "num_objects": len(shifted_samples),
        "shift_ratio": shift_ratio,
        "seed": seed,
        "mean_shift_px": round(sum(shifts) / len(shifts), 3),
        "min_shift_px": round(min(shifts), 3),
        "max_shift_px": round(max(shifts), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic COCO val2017 splits and p1 points for P04 SAM 2."
    )
    parser.add_argument("--annotations", type=Path, required=True, help="Path to instances_val2017.json")
    parser.add_argument("--out-dir", type=Path, default=Path("configs"), help="Output directory")
    parser.add_argument("--n-val", type=int, default=100, help="Number of validation objects")
    parser.add_argument("--n-test", type=int, default=300, help="Number of test objects")
    parser.add_argument("--min-area", type=float, default=1024.0, help="Minimum COCO annotation area")
    parser.add_argument("--max-per-image", type=int, default=3, help="Max objects sampled per image")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for image-level shuffle")
    parser.add_argument(
        "--samples-in",
        type=Path,
        default=None,
        help="Optional existing split JSON to derive an off-center p1 variant from",
    )
    parser.add_argument(
        "--offcenter-out",
        type=Path,
        default=None,
        help="Output path for the off-center p1 split JSON (used with --samples-in)",
    )
    parser.add_argument(
        "--shift-ratio",
        type=float,
        default=0.5,
        help="Fractional radial shift from center toward boundary for off-center p1",
    )
    args = parser.parse_args()

    if args.samples_in is not None:
        if args.offcenter_out is None:
            raise ValueError("--offcenter-out is required when --samples-in is set.")
        metadata = generate_offcenter_samples(
            annotations_path=args.annotations,
            samples_path=args.samples_in,
            out_path=args.offcenter_out,
            shift_ratio=args.shift_ratio,
            seed=args.seed,
        )
    else:
        metadata = generate_splits(
            annotations_path=args.annotations,
            out_dir=args.out_dir,
            n_val=args.n_val,
            n_test=args.n_test,
            min_area=args.min_area,
            max_per_image=args.max_per_image,
            seed=args.seed,
        )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
