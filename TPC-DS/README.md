# TPC-DS Adaptive Sampling Experiments

This repository contains experiments for query-centric optimization on TPC-DS queries. It compares sampling-based and model-assisted strategies for estimating query results with fewer oracle calls.

The main methods are:

- Strategy 1: random sampling baseline
- Strategy 2: decision-tree-based adaptive sampling
- S2 + S1 Hybrid: a combined strategy using model predictions and audit sampling

## Repository Structure

```text
experiments.py      Main experiment runner and plotting logic
adaptivelayer.py    AdaptiveLayer prototype implementation
tree.py             Decision tree wrapper and SQL rule utilities

db/
  README.md         Notes for generating the TPC-DS data locally
  schema.sql        DuckDB table definitions
  load.sql          DuckDB script for loading local CSV files

tpc-ds/             Query SQL files and experiment outputs
figures/            Final plots and result figures
```

Large generated TPC-DS data files are not included in this repository.

## Requirements

Use Python 3.10+.

Install the required packages:

```bash
pip install duckdb pandas numpy scikit-learn scipy matplotlib tqdm
```

If you want to run the notebooks, also install Jupyter:

```bash
pip install jupyter
```

## Prepare The Data

The experiment expects TPC-DS table files under `db/`.

The generated data files are intentionally excluded from GitHub because they are large. To regenerate them, use the official TPC-DS tools or a compatible `tpcds-kit` build.

Example using `dsdgen` at scale factor 1:

```bash
dsdgen -scale 1 -dir ./db -force
```

This project currently expects CSV files with names matching `db/load.sql`, for example:

```text
db/store_sales.csv
db/catalog_sales.csv
db/web_sales.csv
```

If your generator produces `.dat` files with `|` delimiters, convert them to the expected CSV format or update `db/load.sql` accordingly.

## Load The Data

From the repository root, load the schema and data into DuckDB:

```sql
.read db/schema.sql
.read db/load.sql
```

## Run The Experiments

The default experiment is defined in `experiments.py`.

By default, it runs query Q55 with:

- threshold: `0.9`
- sample percentages: `1` to `20`
- number of trials: `20`
- audit sample percentage: `5.0`

Run:

```bash
python experiments.py
```

The script writes result CSV files and plots into the corresponding `tpc-ds/` query directory.

## Run The Notebooks

You can also reproduce or inspect the experiments through the notebooks:

```bash
jupyter notebook
```

Useful notebooks:

```text
TPC-DS_S1.ipynb
TPC-DS_S2.ipynb
TPC-DS_S2_S1_Hybrid.ipynb
TPC-DS_final.ipynb
TPC-DS_Comparison_Plots.ipynb
```

## Notes

Do not commit generated data or cache files such as:

```text
db/*.csv
db/*.dat
*.pkl
__pycache__/
```

These files are ignored by `.gitignore`.
