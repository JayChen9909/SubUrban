"""Exercise the real single-task policy on synthetic geometry and features."""

import argparse
import json
import os
import pickle
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]


def fixture(base, city):
    rng = np.random.default_rng(42)
    records, rows, features = {}, [], []
    for rid in range(250):
        x, y = (rid % 25) * 320, (rid // 25) * 320
        ids = []
        for k in range(3):
            i = len(rows)
            ids.append(i)
            dx, dy = rng.uniform(-90, 90, 2)
            a, b = (x + dx, y + dy) if city == "NYC" else (y + dy, x + dx)
            rows.append(f"site{i},type{(rid + k) % 6},region{rid}\t{a}\t{b}\t{i}\n")
            features.append(rng.normal(size=16))
        records[rid] = dict(
            region_shape=box(x - 100, y - 100, x + 100, y + 100),
            pois=ids,
            population=float(5 + rid % 11 + rng.random()),
        )
        if city == "Beijing":
            records[rid].update(gdp=float(rid + 1), house_price=float(100 + rid % 17))
    if city == "NYC":
        poi = base / "data/OSM/projected/NYC/poi_keywords_kmeans_filtered.txt"
        region = base / "data/OSM/processed/Integral/NYC_data_BM25_keywords_kmeans.pkl"
    else:
        poi = base / "data/Gaode/projected/Beijing/poi_BM25_keywords_kmeans_8000.txt"
        region = base / "data/Gaode/processed/Integral/BJ_data_BM25_keywords_kmeans_8000.pkl"
    bert = base / "embs/BERT" / city / "poi_embeddings_BM25_keywords_kmeans.npy"
    for path in (poi, region, bert):
        path.parent.mkdir(parents=True, exist_ok=True)
    poi.write_text("".join(rows), encoding="utf-8")
    region.write_bytes(pickle.dumps(records))
    np.save(bert, np.asarray(features, dtype=np.float32))
    ids = sorted(records, key=repr)
    random.Random(42).shuffle(ids)
    split = dict(
        training_region_ids=ids[:25], evaluation_region_ids=ids[25:], seed=42, training_fraction=0.1
    )
    (base / "split.json").write_text(json.dumps(split), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=("Beijing", "NYC"), default="NYC")
    city = parser.parse_args().city
    with tempfile.TemporaryDirectory() as path:
        base = Path(path)
        fixture(base, city)
        out = base / "out"
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "run.py"),
                "--city",
                city,
                "--task",
                "population" if city == "NYC" else "housing",
                "--input-root",
                path,
                "--split",
                str(base / "split.json"),
                "--output",
                str(out),
                "--smoke",
            ],
            env=env,
            check=True,
        )
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["n"] == 225 and metrics["dim"] == 16
        assert len(metrics["results"]) == 5
        for run in metrics["results"]:
            assert len(run["folds"]) == 5
            assert (
                sorted(i for f in run["folds"] for i in f["test_region_ids"])
                == metrics["region_ids"]
            )
        assert len(list((out / city).glob("rl_policy_*.pt"))) == 1
        print("Offline synthetic policy and 25 evaluation fits passed.")


if __name__ == "__main__":
    main()
