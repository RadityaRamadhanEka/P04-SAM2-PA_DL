"""Select an image-disjoint instance subset from LVIS v1 validation."""

import json
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from pycocotools.coco import COCO

from src.dataset_coco import compute_interior_point


def prepare_lvis(archive_path: Path, out_dir: Path, *, exclude_paths, n_objects: int, seed: int):
    """Write COCO-style annotations and reproducible prompt coordinates for selected instances."""
    if n_objects < 1:
        raise ValueError("n_objects must be positive.")
    out_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        with archive.open("lvis_v1_val.json") as handle:
            dataset = json.load(handle)
    excluded = {
        row["image_id"] for path in exclude_paths for row in json.loads(path.read_text(encoding="utf-8"))
    }
    by_image = defaultdict(list)
    for ann in dataset["annotations"]:
        if ann["image_id"] not in excluded and ann["area"] >= 1024:
            by_image[ann["image_id"]].append(ann)
    source = COCO()
    source.dataset = dataset
    source.createIndex()
    image_ids = sorted(by_image)
    random.Random(seed).shuffle(image_ids)
    images, annotations, samples = [], [], []
    for image_id in image_ids:
        image = source.imgs[image_id]
        file_name = image["coco_url"].rsplit("/", 1)[-1]
        added = 0
        for ann in sorted(by_image[image_id], key=lambda item: item["id"]):
            gt = source.annToMask(ann).astype(bool)
            area = int(gt.sum())
            if area < 1024:
                continue
            p1_x, p1_y = compute_interior_point(gt)
            name = source.cats[ann["category_id"]]["name"]
            annotations.append(ann)
            samples.append(dict(ann_id=ann["id"], image_id=image_id, category_id=ann["category_id"],
                                category_name=name, file_name=file_name, area=area, p1_x=p1_x, p1_y=p1_y))
            added += 1
            if len(samples) == n_objects or added == 3:
                break
        if added:
            images.append(dict(image, file_name=file_name))
        if len(samples) == n_objects:
            break
    if len(samples) != n_objects:
        raise ValueError(f"Requested {n_objects} objects, but found {len(samples)} valid instances.")

    ann_path = out_dir / "instances_lvis_subset.json"
    sample_path = out_dir / "samples_lvis_subset.json"
    ann_path.write_text(json.dumps(dict(images=images, annotations=annotations, categories=dataset["categories"])),
                        encoding="utf-8")
    sample_path.write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    return ann_path, sample_path
