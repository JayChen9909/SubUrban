"""Mean-pool original (unfiltered) POI rows by region for BERT-Avg."""

import argparse
import pickle
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    features = np.load(args.features, mmap_mode="r", allow_pickle=False)
    with args.regions.open("rb") as handle:
        regions = pickle.load(handle)
    vectors = {}
    for rid, row in regions.items():
        indices = [p["index"] if isinstance(p, dict) else p for p in row["pois"]]
        if not indices:
            continue
        if min(indices) < 0 or max(indices) >= len(features):
            raise ValueError(f"POI index out of bounds in region {rid}")
        embedding = np.mean(features[indices], axis=0)
        if not np.isfinite(embedding).all():
            raise ValueError(f"Nonfinite features in region {rid}")
        vectors[rid] = {"region_embedding": embedding}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        pickle.dump(vectors, handle)


if __name__ == "__main__":
    main()
