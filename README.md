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

Use a fresh output directory for each run. `--reward-model` selects the regressor for CEM and RL feedback (`mlp` by default, or `rf`). The downstream predictor is always an MLP.

### Joint training with a shared region embedding

For Beijing or Shanghai, `--task joint` averages the three cross-validated R² scores with equal weights. One frozen policy expands each context for ten steps. Mean pooling produces one vector per region, shared by all three predictors. Each task has its own `metrics_<task>.json`.

```bash
python run.py --city Beijing --task joint --output outputs/bj-joint
python run.py --city Shanghai --task joint --output outputs/sh-joint
```

### Reproduce the main tables

The main tables use one policy per target, with MLP feedback in Beijing and random forest feedback in Shanghai. Separate policies also let you compare which POI categories each target selects.

```bash
for task in population housing gdp; do
  python run.py --city Beijing --task "$task" --reward-model mlp --output "outputs/bj-$task"
  python run.py --city Shanghai --task "$task" --reward-model rf --output "outputs/sh-$task"
done
```

For Singapore and NYC, use `--task population`. Add `--disable-llm` for the unguided CEM ablation.

Each run uses the [fixed 10%/90% split](splits/). See `config.json` for the run settings and the metrics files (`metrics.json` for a single target) for MAE, RMSE and R² over five folds and five seeds.

[Singapore GDP using population embeddings](data/README.md#singapore-gdp-transfer) · [Baseline evaluation](baselines/README.md)
