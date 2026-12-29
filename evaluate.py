"""Downstream MLP comparison on one shared evaluation pool per city."""

import argparse
import hashlib
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = {"population": "population", "housing": "house_price", "gdp": "gdp"}
METRICS = ("mae", "rmse", "r2")


def read_split(path):
    split = json.loads(path.read_text(encoding="utf-8"))
    train, test = (split[k + "_region_ids"] for k in ("training", "evaluation"))
    if not train or not test or any(type(i) is not int for i in train + test):
        raise ValueError("Expected two nonempty integer ID pools")
    if len(set(train + test)) != len(train + test):
        raise ValueError("Duplicate or overlapping region IDs")
    if len(train) != len(train + test) // 10 or split["seed"] != 42:
        raise ValueError("Expected the seed-42 10/90 split")
    return sorted(test)


def align(records, labels, pool, task, scale=1.0, external_gdp=False):
    """Filter by the common label source before looking up any features."""
    missing = set(pool).difference(labels)
    if missing:
        raise ValueError(f"Missing reference records for {len(missing)} evaluation IDs")
    ids, X, y = [], [], []
    key = LABELS[task]
    for i in pool:
        target = labels[i].get(key)
        if target is None or not np.isfinite(float(target)) or float(target) <= 0:
            continue
        if i not in records:
            raise ValueError(f"Missing embedding for eligible region {i}")
        item = records[i]
        if (
            not external_gdp
            and item.get(key) is not None
            and not np.isclose(float(item[key]), float(target), rtol=1e-7, atol=1e-6)
        ):
            raise ValueError(f"Label mismatch for region {i}")
        vector = np.asarray(item.get("embedding", item.get("region_embedding")), dtype=np.float64)
        if not vector.size or not np.isfinite(vector).all():
            raise ValueError(f"Invalid embedding for region {i}")
        X.append(vector.reshape(-1))
        y.append(float(target) * scale)
        ids.append(i)
    if len(ids) < 25:
        raise ValueError("Need at least 25 eligible rows for validation and five-fold scoring")
    return ids, np.stack(X), np.array(y)


def evaluate(ids, X, y):
    results = []
    for seed in range(5):
        cv = KFold(n_splits=5, shuffle=True, random_state=seed)
        folds = []
        for f, (train, test) in enumerate(cv.split(X)):
            reg = make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    random_state=10 * seed + f,
                    max_iter=300,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                ),
            )
            model = TransformedTargetRegressor(regressor=reg, transformer=StandardScaler())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X[train], y[train])
            pred = model.predict(X[test])
            folds.append(
                dict(
                    train_region_ids=[int(ids[j]) for j in train],
                    test_region_ids=[int(ids[j]) for j in test],
                    mlp_seed=10 * seed + f,
                    convergence_warnings=sum(
                        issubclass(a.category, ConvergenceWarning) for a in caught
                    ),
                    mae=float(mean_absolute_error(y[test], pred)),
                    rmse=float(np.sqrt(mean_squared_error(y[test], pred))),
                    r2=float(r2_score(y[test], pred)),
                )
            )
        results.append(
            dict(
                seed=seed,
                folds=folds,
                **{k: float(np.mean([fold[k] for fold in folds])) for k in METRICS},
            )
        )
    summary = {
        k: dict(
            mean=float(np.mean([r[k] for r in results])),
            std_sample=float(np.std([r[k] for r in results], ddof=1)),
        )
        for k in METRICS
    }
    return dict(summary=summary, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", required=True, type=Path, help="Trusted region pickle")
    parser.add_argument("--labels", required=True, type=Path, help="Common trusted region pickle")
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--task", choices=LABELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-scale", type=float, default=1.0)
    parser.add_argument(
        "--singapore-gdp",
        action="store_true",
        help="Use recomputed GDP labels with Singapore population embeddings",
    )
    args = parser.parse_args()
    if args.singapore_gdp:
        original = Path(__file__).resolve().parent / "splits/Singapore.json"
        if (
            args.task != "gdp"
            or args.label_scale != 1
            or json.loads(args.split.read_text()) != json.loads(original.read_text())
        ):
            parser.error("Recomputed GDP requires the Singapore split and scale 1")
    if not np.isfinite(args.label_scale) or args.label_scale <= 0:
        parser.error("--label-scale must be finite and positive")
    if args.output.exists():
        parser.error("Output already exists")
    pool = read_split(args.split)
    with args.embeddings.open("rb") as handle:
        records = pickle.load(handle)
    with args.labels.open("rb") as handle:
        labels = pickle.load(handle)
    ids, X, y = align(records, labels, pool, args.task, args.label_scale, args.singapore_gdp)
    result = evaluate(ids, X, y)
    result.update(
        task=args.task,
        singapore_gdp=args.singapore_gdp,
        label_scale=args.label_scale,
        n=len(ids),
        dim=X.shape[1],
        region_ids=ids,
        excluded_label_ids=sorted(set(pool) - set(ids)),
        labels_sha256=hashlib.sha256(y.astype("<f8").tobytes()).hexdigest(),
        split_sha256=hashlib.sha256(args.split.read_bytes()).hexdigest(),
        features_sha256=hashlib.sha256(X.astype("<f8").tobytes()).hexdigest(),
    )
    payload = json.dumps(result, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(payload + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
