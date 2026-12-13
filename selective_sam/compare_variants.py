"""Paired 2x2 comparison of zoom and gate weighting on the official test manifest."""

import csv
import json
from pathlib import Path

import numpy as np


METHODS = ("published", "zoom", "weighted_gate", "both")
CONDITIONS = ("clean", "damaged", "equal_mix")
# Coefficients refer to METHODS in order. The interaction is the difference
# between the gate's incremental gain with and without zoom.
CONTRASTS = {
    "zoom - published": (-1, 1, 0, 0),
    "weighted_gate - published": (-1, 0, 1, 0),
    "both - published": (-1, 0, 0, 1),
    "zoom - weighted_gate": (0, 1, -1, 0),
    "both - zoom": (0, -1, 0, 1),
    "both - weighted_gate": (0, 0, -1, 1),
    "interaction": (1, -1, -1, 1),
}


def read_scores(path):
    scores = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["image_id"], row["target_id"], row["condition"]
            values = np.array([float(row["selective"]), float(row["selective_zoom"])])
            if key in scores or not np.all((0 <= values) & (values <= 1)):
                raise ValueError(f"Duplicate key or invalid IoU in {path}: {key}")
            scores[key] = values
    return scores


def scene_totals(manifest, published, weighted):
    groups = sorted({row["group"] for row in manifest})
    group_index = {group: i for i, group in enumerate(groups)}
    totals = np.zeros((len(groups), 2, len(METHODS)))
    counts = np.zeros((len(groups), 2), dtype=int)
    seen = set()
    for row in manifest:
        conditions = [variant["condition"] for variant in row["depth_variants"]]
        if len(conditions) != 2 or conditions.count("clean") != 1:
            raise ValueError(f"Expected a clean and an assigned damaged input for {row['id']}")
        group = group_index[row["group"]]
        for target in row["targets"]:
            for condition in conditions:
                key = row["id"], target["id"], condition
                if key in seen:
                    raise ValueError(f"Duplicate manifest key: {key}")
                if key not in published or key not in weighted:
                    raise ValueError(f"Missing paired prediction for {key}")
                seen.add(key)
                index = int(condition != "clean")
                totals[group, index] += np.concatenate([published[key], weighted[key]])
                counts[group, index] += 1
    if seen != published.keys() or seen != weighted.keys() or np.any(counts == 0):
        raise ValueError("Manifest and evaluated target-condition pairs do not agree")
    return totals, counts


def condition_means(totals, counts):
    means = totals / counts[..., None]
    return np.concatenate([means, means.mean(axis=-2, keepdims=True)], axis=-2)


def intervals(totals, counts, replicates=100_000):
    coefficients = np.array(list(CONTRASTS.values())).T
    observed = condition_means(totals.sum(axis=0), counts.sum(axis=0)) @ coefficients
    rng = np.random.default_rng(42)
    bootstrap = np.empty((replicates, *observed.shape))
    for start in range(0, replicates, 500):
        block = bootstrap[start:start + 500]
        idx = rng.integers(len(counts), size=(len(block), len(counts)))
        block[:] = condition_means(totals[idx].sum(axis=1), counts[idx].sum(axis=1)) @ coefficients
    # One critical value for all contrasts and depth conditions. Resample the
    # entire scene together to preserve the pairing across targets and methods.
    se = bootstrap.std(axis=0, ddof=1)
    scaled = np.divide(bootstrap - observed, se, out=np.zeros_like(bootstrap), where=se > 0)
    critical = np.quantile(np.max(np.abs(scaled), axis=(1, 2)), .95)
    pointwise = np.quantile(bootstrap, [.025, .975], axis=0)
    return observed, observed - critical * se, observed + critical * se, pointwise


def main():
    manifest = [json.loads(line) for line in Path("manifests/test.jsonl").read_text().splitlines()]
    root = Path("results")
    filename = f"zoom_test_{len(manifest)}.csv"
    totals, counts = scene_totals(manifest, read_scores(root / filename),
                                  read_scores(root / "iou_weighted" / filename))
    means = condition_means(totals.sum(axis=0), counts.sum(axis=0))
    delta, low, high, pointwise = intervals(totals, counts)
    result = {
        "images": len(manifest), "scenes": len(counts), "targets_per_condition": counts.sum(axis=0).tolist(),
        "bootstrap": {"unit": "scene", "replicates": 100_000, "seed": 42,
                      "interval": "simultaneous 95% max-standardized-deviation", "comparisons": int(delta.size)},
        "mean_iou": {c: dict(zip(METHODS, row)) for c, row in zip(CONDITIONS, means)},
        "contrasts_pp": {c: {name: {"delta": 100 * delta[i, j],
                                    "simultaneous_95": [100 * low[i, j], 100 * high[i, j]],
                                    "pointwise_95": (100 * pointwise[:, i, j]).tolist()}
                             for j, name in enumerate(CONTRASTS)} for i, c in enumerate(CONDITIONS)},
    }
    output = root / "gate_zoom_comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
