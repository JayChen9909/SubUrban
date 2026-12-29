import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from evaluate import read_split, align, evaluate
from model.SubUrban_model import (
    evaluate_repeat_5fold,
    make_region_split,
    mixed_task_score,
    sample_hard_selection,
    compute_region_representation_avg,
)
from run import ROOT, commands


class ProtocolTests(unittest.TestCase):
    def test_archived_ids(self):
        for city, size in {
            "Beijing": 1253,
            "Shanghai": 1382,
            "NYC": 2280,
            "Singapore": 2601,
        }.items():
            path = ROOT / "splits" / (city + ".json")
            test = read_split(path)
            raw = json.loads(path.read_text())
            self.assertEqual(len(test), size - size // 10)
            ids = raw["training_region_ids"] + test
            with tempfile.TemporaryDirectory() as directory:
                new = Path(directory) / "test.json"
                self.assertEqual(make_region_split(ids, path), make_region_split(ids, new))

    def test_invalid_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ids.json"
            make_region_split(range(100), path)
            with self.assertRaises(ValueError):
                make_region_split(range(99), path)
            data = json.loads(path.read_text())
            data["training_region_ids"][0] = data["evaluation_region_ids"][0]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                read_split(path)

    def test_one_hot_policy(self):
        args = commands("Shanghai", "housing", "split.json", False, False)
        for flag, value in {
            "--reward-model": "mlp",
            "--housing_weight": "1",
            "--population_weight": "0",
            "--gdp_weight": "0",
            "--rl_rounds": "10",
            "--test_rounds": "10",
            "--cem_iterations": "15",
            "--cem_samples": "30",
        }.items():
            self.assertEqual(args[args.index(flag) + 1], value)

    def test_joint_policy(self):
        for city in ("Beijing", "Shanghai"):
            args = commands(city, "joint", "split.json", False, False)
            weights = {
                task + "_r2": float(args[args.index("--" + task + "_weight") + 1])
                for task in ("population", "housing", "gdp")
            }
            self.assertEqual(list(weights.values()), [1 / 3] * 3)
            scores = dict(population_r2=0.6, housing_r2=-0.1, gdp_r2=0.4)
            self.assertAlmostEqual(mixed_task_score(scores, weights), 0.3)
            self.assertEqual(args[args.index("--test_rounds") + 1], "10")

    def test_reward_model(self):
        args = commands("Shanghai", "housing", "split.json", False, False, reward_model="rf")
        self.assertEqual(args[args.index("--reward-model") + 1], "rf")
        with patch("model.SubUrban_model.evaluate_mlp_5fold_single", return_value=(1, 0, 0)) as mlp:
            evaluate_repeat_5fold(np.zeros((25, 2)), np.arange(25))
            self.assertEqual([c.kwargs["random_state"] for c in mlp.call_args_list], list(range(5)))

    def test_shanghai_rf_feedback(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(25, 4)).astype(np.float32)
        y = 10 + x[:, 1].astype(float)
        expected = []
        for seed in range(2):
            folds = []
            for train, test in KFold(5, shuffle=True, random_state=seed).split(x):
                rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
                pred = rf.fit(x[train], y[train]).predict(x[test])
                folds.append((
                    r2_score(y[test], pred),
                    mean_absolute_error(y[test], pred),
                    np.sqrt(mean_squared_error(y[test], pred)),
                ))
            expected.append(np.mean(folds, axis=0))
        actual = evaluate_repeat_5fold(x, y, repeats=2, reward_model="rf")
        for k, values in zip(("r2", "mae", "rmse"), np.array(expected).T):
            self.assertAlmostEqual(actual[k + "_mean"], np.mean(values))
            self.assertAlmostEqual(actual[k + "_std"], np.std(values))

    def test_filter_and_coverage(self):
        labels = {i: {"population": i} for i in range(32)}
        labels[2]["population"] = np.nan
        vectors = {i: {"region_embedding": [i, -i]} for i in range(1, 32)}
        pool = list(range(32))
        ids, _, y = align(vectors, labels, pool, "population", scale=1000.0)
        self.assertEqual(ids, [1] + list(range(3, 32)))
        np.testing.assert_array_equal(y, np.array(ids) * 1000)
        vectors[3]["population"] = -1
        with self.assertRaisesRegex(ValueError, "Label mismatch"):
            align(vectors, labels, pool, "population")
        del vectors[3]
        with self.assertRaisesRegex(ValueError, "Missing embedding"):
            align(vectors, labels, pool, "population")

    def test_selection_and_pooling(self):
        logits = torch.tensor([0.0, 3.0, 8.0, 2.0], requires_grad=True)
        eligible = torch.tensor([0, 1, 3])
        selected, loss = sample_hard_selection(logits, eligible, 2, deterministic=True)
        self.assertEqual(selected, [1, 3])
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[2].item(), 0.0)
        self.assertTrue(
            torch.equal(
                compute_region_representation_avg(torch.tensor([[1.0, 2.0], [5.0, 6.0]])),
                torch.tensor([3.0, 4.0]),
            )
        )

    def test_real_mlp(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(50, 4))
        y = 10 + x[:, 1]
        ids = list(range(101, 151))
        random.Random(10).shuffle(ids)
        output = evaluate(ids, x, y)
        self.assertEqual(len(output["results"]), 5)
        for result in output["results"]:
            held = []
            self.assertEqual(len(result["folds"]), 5)
            for f, fold in enumerate(result["folds"]):
                self.assertEqual(fold["mlp_seed"], result["seed"] * 10 + f)
                self.assertTrue(set(fold["train_region_ids"]).isdisjoint(fold["test_region_ids"]))
                held.extend(fold["test_region_ids"])
            self.assertCountEqual(ids, held)
        scores = [r["r2"] for r in output["results"]]
        self.assertAlmostEqual(np.std(scores, ddof=1), output["summary"]["r2"]["std_sample"])


if __name__ == "__main__":
    unittest.main()
