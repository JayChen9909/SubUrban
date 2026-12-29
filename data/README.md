# Data guide

## Inspect the example

[Six synthetic POIs](sample/poi.txt) occupy [two fictional polygons](sample/regions.json). Coordinates use a local metre grid. Each line of the [filtered example](sample/poi_BM25_keywords_kmeans_8000.txt) ends with a zero-based row ID in the original file. For example, the library is row 2 in the original file and feature row 1 after filtering. The station is 10 m outside region 10.

```bash
python scripts/check_sample.py
```

The example illustrates the file format. For a runnable small experiment, `python scripts/smoke.py` generates a larger synthetic dataset with the same indexing convention. The files in `splits/` contain only integer region IDs and split settings. No city observations or geometries are included.

## Prepared inputs

Place the following files under the input root. `CITY` is one of `Beijing`, `Shanghai`, `Singapore` or `NYC`. The corresponding `CODE` values are `BJ`, `SH`, `SG` and `NYC`.

| Input | Beijing and Shanghai | Singapore and NYC |
| --- | --- | --- |
| Filtered POIs | `data/Gaode/projected/CITY/poi_BM25_keywords_kmeans_8000.txt` | `data/OSM/projected/CITY/poi_keywords_kmeans_filtered.txt` |
| Region dictionary | `data/Gaode/processed/Integral/CODE_data_BM25_keywords_kmeans_8000.pkl` | `data/OSM/processed/Integral/CODE_data_BM25_keywords_kmeans.pkl` |
| Feature array | `embs/BERT/CITY/poi_embeddings_BM25_keywords_kmeans.npy` | `embs/BERT/CITY/poi_embeddings_BM25_keywords_kmeans.npy` |

The UTF-8 text format has no header. Raw rows have three tab-separated fields. Filtered rows append an integer ID. For Gaode, use `name,category,address<TAB>northing<TAB>easting<TAB>original_id`. For OSM, use `text,category<TAB>easting<TAB>northing<TAB>original_id`. Coordinates must be in the projected metre system used for that city's polygons. Each row of the feature array corresponds to the same row in the filtered file. Paper experiments use 768-dimensional BERT features.

The region pickle maps integer IDs to records with a projected Shapely `region_shape`, a list `pois` of records with an original `index`, and target fields `population`, `house_price` and `gdp` where available. Use trusted local pickles only. A different region partition or ID assignment requires a new split. For custom data, pass `--split path/to/split.json` with the same schema as [the Beijing manifest](../splits/Beijing.json). Keep the 10% training IDs disjoint from all evaluation IDs and use the same manifest across tasks.

## Preparing raw files

Use a fresh working copy for preprocessing. The scripts create intermediate files below `data/`, `tmp/` and `embs/`. Regenerate the keyword, segmentation and feature caches together when changing a POI source. Prepare the original `poi.txt` in `data/DATASET/projected/CITY/`. An optional `district_desc_keywords_kmeans.txt` there provides district names and search terms in the generator's tab-separated format.

- **Beijing and Shanghai** use Gaode Map records and road-network regions. Under `data/Gaode/processed/` supply `region/beijing_road_geometry.pkl` or `region/shanghai_road_geometry.pkl` with the original polygon order, and `population/beijing_pop.csv` or `population/shanghai_pop.csv` with `FID`, `PERCENTAGE` and `gridcode`. For the other tasks add `house/CITY_house_data.txt` and `GDP/CODE_gdp.txt`. The house file uses columns 3–5 for the two coordinates and price, and the GDP file starts with easting, northing and GDP. Both are tab-separated with headers. The model's 100 m coverage cells are internal to the policy. The prediction units remain road regions.
- **Singapore** uses OSM POIs and `data/OSM/raw/Singapore_pop_density.json` with entries keyed by region ID containing a WGS84 `polygon`, `area` and `population`. The evaluation converts the original stored population density by a factor of 1,000.
- **NYC** uses OSM POIs and `data/OSM/raw/NYC_RegionDCL.pkl` with region shapes and population labels. The parser expects `shape` and `population` per entry.

Sources include [Gaode Map](https://lbs.amap.com/), [OpenStreetMap](https://www.openstreetmap.org/copyright), [WorldPop](https://hub.worldpop.org/) and [NYC Planning](https://www.nyc.gov/planning). Obtain files under their applicable terms. New downloads can differ in date, filtering and region IDs. The repository expects prepared spatial inputs and does not distribute source snapshots.

## Singapore GDP transfer

Use the 2019 cell totals from [Global gridded GDP under the historical and future scenarios](https://doi.org/10.5281/zenodo.7898409). Extract `GDP2019.tif` from `GDP_2010-2010.7z`. The reconstruction script checks the raster digest, validates coverage, projects to EPSG:6933 and allocates totals by polygon overlap. The output unit is millions of 2005 PPP international dollars per square kilometre. Use the frozen Singapore population vectors for this evaluation.

```bash
python preprocess/singapore_gdp.py --regions data/OSM/processed/Integral/SG_data.pkl --raster GDP2019.tif --output outputs/sg-labels.pkl
python evaluate.py --embeddings outputs/sg-pop/Singapore/SubUrban_single_task_emb_*.pkl --labels outputs/sg-labels.pkl --split splits/Singapore.json --task gdp --singapore-gdp --output outputs/sg-gdp.json
```

The wildcard assumes Bash and exactly one matching embedding file. The `--singapore-gdp` option uses the reconstructed labels in place of any GDP field stored with the population vectors.
