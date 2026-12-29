# SubUrban

**Adaptive Urban Region Representation with Submodular-Aware Reinforcement Learning**

## 1. Install and test

Use Python 3.10–3.12. Run these commands from the repository root in Bash.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/smoke.py
```

The CPU test runs training and evaluation on synthetic data without an API key.

## 2. Prepare city data

Full datasets and checkpoints are excluded. Follow the [data guide](data/README.md) for input files and region IDs.

For LLM guidance, set `OPENAI_API_KEY` and `SUBURBAN_OPENAI_MODEL` in your environment. Choose a chat model supporting `reasoning_effort` and `max_completion_tokens`. API calls may incur charges.

If starting from raw files, run the following for each city. Skip this step with [prepared inputs](data/README.md#prepared-inputs).

```bash
python -m pip install -r preprocess/requirements.txt
bash scripts/prepare.sh Beijing
```

## 3. Train and evaluate

Train a separate policy for each city and task. For the paper's Beijing and Shanghai runs, use MLP feedback in Beijing and random forest feedback in Shanghai.

```bash
for task in population housing gdp; do
  python run.py --city Beijing --task "$task" --reward-model mlp --output "outputs/bj-$task"
  python run.py --city Shanghai --task "$task" --reward-model rf --output "outputs/sh-$task"
done
```

`--reward-model` defaults to `mlp` and controls only the CEM and RL feedback. Both settings use an MLP for downstream evaluation.

Use a new output directory for each run. With prepared inputs, add `--disable-llm` for the unguided CEM ablation.

| `--city` | `--task` |
| --- | --- |
| `Beijing`, `Shanghai` | `population`, `housing`, `gdp` |
| `Singapore`, `NYC` | `population` |

Each run uses the [fixed 10%/90% split](splits/). See `config.json` for the run settings and `metrics.json` for MAE, RMSE and R² over five folds and five seeds.

[Singapore GDP using population embeddings](data/README.md#singapore-gdp-transfer) · [Baseline evaluation](baselines/README.md)
