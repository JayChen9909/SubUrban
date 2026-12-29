"""Run one policy in an isolated directory and score its frozen region vectors."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODES = {"Beijing": "BJ", "Shanghai": "SH", "Singapore": "SG", "NYC": "NYC"}
TASKS = ("population", "housing", "gdp")


def inputs(root, city):
    gaode = city in ("Beijing", "Shanghai")
    data = root / "data" / ("Gaode" if gaode else "OSM")
    suffix = "_8000" if gaode else ""
    name = "poi_BM25_keywords_kmeans_8000.txt" if gaode else "poi_keywords_kmeans_filtered.txt"
    return [
        data / "projected" / city / name,
        data / "processed" / "Integral" / f"{CODES[city]}_data_BM25_keywords_kmeans{suffix}.pkl",
        root / "embs" / "BERT" / city / "poi_embeddings_BM25_keywords_kmeans.npy",
    ]


def commands(city, task, split, offline, smoke, reward_model="mlp"):
    args = [
        sys.executable,
        str(ROOT / "model/SubUrban_model.py"),
        "--city",
        city,
        "--reward-model",
        reward_model,
        "--region_split_path",
        str(split),
        "--split_seed",
        "42",
        "--rl_topk",
        "50",
        "--candidate_buffer",
        "500",
        "--grid_size",
        "100",
        "--fixed_buffer",
        "500",
        "--expand_steps",
        "1",
        "--cem_iterations",
        "1" if smoke else "15",
        "--cem_samples",
        "3" if smoke else "30",
        "--rl_rounds",
        "1" if smoke else "10",
        "--test_rounds",
        "1" if smoke else "10",
    ]
    if city in ("Beijing", "Shanghai"):
        for key in TASKS:
            weight = str(1 / len(TASKS)) if task == "joint" else str(int(key == task))
            args += ["--" + key + "_weight", weight]
    if offline or smoke:
        args.append("--disable_llm")
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--city", choices=CODES, required=True)
    p.add_argument(
        "--task", choices=(*TASKS, "joint"), required=True,
        help="Use joint in Beijing or Shanghai to train one policy with equal task weights.",
    )
    p.add_argument("--output", type=Path, required=True, help="New directory, one per run")
    p.add_argument(
        "--reward-model", choices=("mlp", "rf"), default="mlp",
        help="Regressor for CEM and RL feedback. Frozen vectors are always evaluated with an MLP.",
    )
    p.add_argument("--input-root", type=Path, default=ROOT)
    p.add_argument("--split", type=Path, help="Alternative manifest for a custom dataset")
    p.add_argument("--disable-llm", action="store_true", help="Run CEM without LLM guidance")
    p.add_argument("--smoke", action="store_true", help="Short offline test with a custom split")
    args = p.parse_args()
    if args.city in ("Singapore", "NYC") and args.task != "population":
        p.error("Train the population policy for Singapore and NYC")
    if args.smoke and not args.split:
        p.error("Pass a custom split for the smoke test")
    if not (args.smoke or args.disable_llm):
        for key in ("OPENAI_API_KEY", "SUBURBAN_OPENAI_MODEL"):
            if not os.getenv(key):
                p.error(f"Missing {key}. Use --disable-llm for unguided CEM")
    root = args.input_root.resolve()
    out = args.output.resolve()
    manifest = args.split or ROOT / "splits" / f"{args.city}.json"
    for path in [manifest, *inputs(root, args.city)]:
        if not path.is_file():
            p.error(f"Missing input {path}")
    out.mkdir(parents=True, exist_ok=False)
    split = out / "split.json"
    shutil.copyfile(manifest, split)
    env = dict(
        os.environ,
        SUBURBAN_INPUT_ROOT=str(root),
        SUBURBAN_OUTPUT_DIR=str(out),
        PYTHONUTF8="1",
        PYTHONHASHSEED="42",
    )
    cmd = commands(args.city, args.task, split, args.disable_llm, args.smoke, args.reward_model)
    targets = TASKS if args.task == "joint" else (args.task,)
    config = dict(
        evaluation_tasks=targets,
        city=args.city,
        task=args.task,
        reward_model=args.reward_model,
        smoke=args.smoke,
        paper_ids=args.split is None,
        llm_model=None if "--disable_llm" in cmd else env["SUBURBAN_OPENAI_MODEL"],
        parameters=cmd[2:],
    )
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    subprocess.run(cmd, check=True, env=env)
    files = list((out / args.city).glob("SubUrban_*_task_emb_*.pkl"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one embedding file, found {len(files)}")
    scale = "1000" if args.city == "Singapore" else "1"
    for target in targets:
        filename = f"metrics_{target}.json" if args.task == "joint" else "metrics.json"
        print(f"Downstream MLP evaluation: {target}", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "evaluate.py"),
                "--embeddings",
                str(files[0]),
                "--labels",
                str(inputs(root, args.city)[1]),
                "--label-scale",
                scale,
                "--task",
                target,
                "--split",
                str(split),
                "--output",
                str(out / filename),
            ],
            check=True,
            env=env,
        )


if __name__ == "__main__":
    main()
