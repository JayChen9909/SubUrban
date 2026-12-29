# SubUrban

**Adaptive Urban Region Representation with Submodular-Aware Reinforcement Learning**

SubUrban builds a spatial context for each region from Web map points of interest (POIs). A map can list several entries for one building and place a metro station just outside the region. SubUrban selects representative entries inside the boundary, learns how far to search, and ranks nearby POIs using the places already selected. The final region vector is the mean of the selected BERT embeddings.

[Quick start](#quick-start) · [Data and sample](data/README.md) · [Training](#train-and-evaluate) · [Evaluation](#evaluation-protocol) · [Baselines](baselines/README.md)

## Quick start

Use Python 3.10–3.12 in a clean environment. For GPU training, install the PyTorch build for your CUDA runtime before installing the core requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_sample.py
python -m unittest discover -s tests -v
python scripts/smoke.py
python scripts/smoke.py --city Beijing
```

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

The [six-POI example](data/sample) fits on one screen. The first check shows why original POI IDs and feature rows differ and how a station becomes a candidate across the street. Each smoke test creates 250 synthetic regions in a temporary directory, runs a short CPU experiment with CEM, policy training and frozen inference, and checks 25 downstream MLP fits. These tests use synthetic features, require no API key or city files, and delete their temporary outputs on exit.

## Project structure

| Path | Contents |
| --- | --- |
| [preprocess/](preprocess) | Region assignment, keyword generation, BM25 retrieval, spatial clustering and optional Singapore GDP aggregation |
| [baselines/BERT/](baselines/BERT) | POI text encoder and BERT-Avg |
| [model/SubUrban_model.py](model/SubUrban_model.py) | Category calibration, adaptive search, POI selection, policy optimization and frozen inference |
| [data/](data) | Input specification and synthetic example |
| [splits/](splits) | Fixed training and evaluation region IDs for four cities |
| [scripts/](scripts) | Preprocessing, run wrapper and offline checks |
| [run.py](run.py) · [evaluate.py](evaluate.py) | Isolated experiments and shared downstream scoring |

## Prepare the inputs

The [data guide](data/README.md) describes both the raw and processed layouts. Full POI collections, region geometries, labels, keyword caches, embeddings and checkpoints stay outside Git. If you already have the three prepared files for a city, proceed directly to training.

For raw inputs, install the additional dependencies. The script reuses a local keyword file if available. Otherwise it queries a language model. BERT weights are loaded through Transformers.

```bash
python -m pip install -r preprocess/requirements.txt
bash scripts/prepare.sh Beijing
```

### Language model configuration

For keyword generation or guided CEM, supply `OPENAI_API_KEY` through your environment or secret manager. Set `SUBURBAN_OPENAI_MODEL` to an available chat model that supports `max_completion_tokens` and `reasoning_effort`. The default effort is `low`. Record the model and cache the keyword file for each run. External requests can incur fees and send district prompts or CEM summaries to the provider. Use only data you are authorized to share. Keep API credentials out of source files.

With prepared inputs, `--disable-llm` runs the unguided CEM ablation offline. The full configuration uses LLM guidance.

## Train and evaluate

Run from the repository root. Choose a fresh output directory for every experiment. Both `python run.py` and `bash scripts/run_SubUrban.sh` accept the same arguments.

```bash
python run.py --city Beijing --task population --output outputs/bj-pop
python run.py --city Shanghai --task housing --output outputs/sh-house
python run.py --city Singapore --task population --output outputs/sg-pop
python run.py --city NYC --task population --output outputs/nyc-pop
```

To run all six road-region experiments in Beijing and Shanghai, use a separate output tree.

```bash
for city in Beijing Shanghai; do
  for task in population housing gdp; do
    python run.py --city "$city" --task "$task" --output "outputs/road/$city/$task" || exit 1
  done
done
```

Use `--input-root PATH` to locate `data/` and `embs/` elsewhere. The launcher copies the split into the run directory, records the settings in `config.json`, saves model artifacts under the city name, and writes the final fold scores to `metrics.json`. Existing output directories are protected against accidental reuse.

### Policy learning

1. Retrieve an initial context using district keywords, BM25 and spatial clustering. Use a 500 m initial buffer and warm up the controller for 10 epochs.
2. Score 30 category-weight vectors per CEM iteration using one deterministic expansion at 500 m. Run up to 15 iterations with early stopping and retain the highest-scoring vector from the last completed iteration.
3. Train for 10 rounds. The controller uses coverage, category diversity and radius. The selection policy ranks candidates and samples inclusions during learning. The per-step budget is 50 POIs.
4. Freeze the policy and perform 10 deterministic expansion steps. Mean-pool the final POI text embeddings. Use a separate downstream model for each prediction target.

The public implementation uses MLP feedback during calibration and training, based on the Beijing implementation. The launcher selects one feedback target per Beijing or Shanghai run. Singapore and NYC use population feedback. The Singapore GDP transfer experiment reuses the population vectors. Regenerating POI inputs or changing model responses can change the selected contexts. The release does not bundle historical run artifacts.

## Evaluation protocol

| City | Region partition | Policy pool | Evaluation pool | Targets |
| --- | --- | ---: | ---: | --- |
| Beijing | Road network | 125 | 1,128 | Population density, house price, GDP density |
| Shanghai | Road network | 138 | 1,244 | Population density, house price, GDP density |
| Singapore | Local regions | 260 | 2,341 | Population density, GDP density transfer |
| NYC | Local regions | 228 | 2,052 | Population density |

Counts precede label filtering. Each city has one seed-42 split. The policy uses the 10% pool for warmup, CEM and updates. The 90% pool supplies the downstream folds. For each target, retain finite positive labels, sort eligible IDs, and shuffle five folds with each seed from 0 to 4. Neighboring regions can share POIs. These are random region folds.

Each fold fits feature and target scalers using the training fold and trains a fresh MLP with hidden sizes 64 and 32. Its seed is `10 * shuffle_seed + fold_index`. Early stopping uses 10% validation, 15 iterations of patience and a 300-iteration cap. Average MAE, RMSE and R² over the five folds, then report the mean and sample standard deviation of the five seed averages. Use `metrics.json` for the final results. The model's per-round diagnostics use a different aggregation order and standard deviation convention.

See [external embedding evaluation](baselines/README.md) for the shared interface and [Singapore GDP transfer](data/README.md#singapore-gdp-transfer) for the label reconstruction procedure.
