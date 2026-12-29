# Comparing frozen representations

The included BERT-Avg reference pools the original POI embeddings within each region. Generate the unfiltered region and BERT files first. For a Beijing example, run these commands at the repository root.

```bash
python preprocess/preprocess.py --city Beijing
python baselines/BERT/BERT_encode.py --city Beijing --mode original
python baselines/BERT/average.py --regions data/Gaode/processed/Integral/BJ_data.pkl --features embs/BERT/Beijing/poi_embeddings.npy --output outputs/bj-bert.pkl
python evaluate.py --embeddings outputs/bj-bert.pkl --labels data/Gaode/processed/Integral/BJ_data_BM25_keywords_kmeans_8000.pkl --split splits/Beijing.json --task population --output outputs/bj-bert-pop.json
```

## External models

To evaluate existing CityFM, HGI, GraphSAGE, OpenAI-Avg or other frozen features, supply a trusted Python pickle indexed by the same integer region IDs. Use a one-dimensional array for each vector. The evaluator accepts `region_embedding` or `embedding`.

```python
records = {10: {"region_embedding": [0.1, 0.8]}, 20: {"region_embedding": [0.3, 0.2]}}
```

Use the same label file, split, target, and units for every method. The label key for `housing` is `house_price`. For Singapore population use `--label-scale 1000` with the original stored labels. The evaluation stops if any eligible region lacks a vector. An external model may use additional training data or a different protocol. This generic command scores one fixed embedding set on all five seeds. For seed-specific representations such as the paper's DGI runs, match each seed to its corresponding embedding before aggregating. Third-party training implementations and checkpoints are outside this release.

Before comparing two output files, verify that `region_ids`, `labels_sha256`, and each fold's train and test IDs agree. Fold metrics and convergence warning counts are recorded for every fit.
