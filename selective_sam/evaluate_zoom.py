"""Paired evaluation of the released selector, box clipping, and selective zoom."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .corruption import corrupt_depth
from .data import official_full_records
from .infer_baseline import SelectivePredictorBaseline
from .manifest import depth_variants, discover, materialize_targets
from .samples import load_sample, read_manifest
from .zoom import place_box_mask, zoom_window


def mask_iou(pred, truth, valid):
    intersection = np.count_nonzero(pred & truth & valid)
    union = np.count_nonzero((pred | truth) & valid)
    return intersection / union if union else 1.0


def compare_image(predictor, row, root):
    sample = load_sample(row, root, check_hash=True)
    rgb, shape = sample["rgb"], sample["shape"]
    with torch.inference_mode():
        features = predictor.model.encode_rgb(rgb)
    for variant in row["depth_variants"]:
        condition = variant["condition"]
        depth, valid = corrupt_depth(sample["depth"], sample["valid"], condition,
                                     variant["strength"], variant["seed"])
        for target, truth in zip(row["targets"], sample["masks"]):
            box = target["box"]
            base = predictor._predict_view(rgb, depth, valid, box, "selective", features)
            original = base["mask"]
            clipped = place_box_mask(original, box, shape)
            window = zoom_window(box, shape)
            refined = predictor._select_zoom(rgb, depth, valid, box, base, window)
            scores = {key: mask_iou(mask, truth, sample["gt_valid"])
                      for key, mask in (("selective", original), ("clip_only", clipped),
                                        ("selective_zoom", refined["mask"]))}
            yield {"image_id": row["id"], "target_id": target["id"], "condition": condition,
                   "zoom_selected": refined["zoom_selected"], **scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--limit", type=int, help="Evaluate a fixed hash-ordered sample of images")
    parser.add_argument("--config", default="configs/final.yaml")
    parser.add_argument("--gate-dir", type=Path, help="Compare zoom using a trained gate bundle")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    torch.set_num_threads(4)
    config = yaml.safe_load(Path(args.config).read_text())
    data = config["data"]
    root = Path(data["root"])
    if (Path("manifests") / f"{args.split}.jsonl").is_file():
        rows = read_manifest(args.split)
    else:
        splits, _ = official_full_records(discover(root), config["seed"])
        rows = splits[args.split]
    rows.sort(key=lambda row: hashlib.sha256(row["id"].encode()).digest())
    rows = rows[:args.limit]
    if not rows:
        raise ValueError("Empty evaluation split")
    predictor = SelectivePredictorBaseline(config_path=args.config, gate_dir=args.gate_dir)
    records = []
    for i, row in enumerate(rows, 1):
        if "targets" not in row:
            targets, _ = materialize_targets(root, [row], data["min_target_area"],
                                             data["max_targets_per_image"], data["small_area_fraction_lt"],
                                             data["medium_area_fraction_lt"], {})
            row = targets[0]
            row["depth_variants"] = depth_variants(config, row["id"])
        records.extend(compare_image(predictor, row, root))
        if i % 25 == 0:
            print(f"{args.split} {i}/{len(rows)}", flush=True)
    directory = Path("results")
    if args.gate_dir is not None:
        directory = directory / args.gate_dir.name
    path = directory / f"zoom_{args.split}_{len(rows)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    for condition in ("clean", "damaged"):
        pairs = [r for r in records if (r["condition"] == "clean") == (condition == "clean")]
        means = {key: np.mean([r[key] for r in pairs])
                 for key in ("selective", "clip_only", "selective_zoom")}
        print(json.dumps({"split": args.split, "condition": condition, "images": len(rows),
                          "targets": len(pairs), **means}))


if __name__ == "__main__":
    main()
