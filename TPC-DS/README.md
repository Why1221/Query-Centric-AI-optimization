# TPC-DS experiments

These experiments evaluate aggregate error and the number of distinct oracle rows requested by AQP and PM. Predicate labels are materialized by the provided SQL. The experiments replay those labels; they do not run or time a live upstream classifier.

Run commands below from `TPC-DS/`, using the CPU environment described in the root README.

## Generate the database

```bash
python -m pip install -r requirements.txt
python prepare.py --database data/tpcds.duckdb
```

The generator uses the [DuckDB TPC-DS extension](https://duckdb.org/docs/current/core_extensions/tpcds). Its first use downloads the extension. The default scale factor is sufficient for all supplied queries; smaller databases may produce empty query populations. Allow several GB of disk space for the generated database and temporary files. The script refuses to overwrite an existing database.

The code also accepts a CSV export containing `schema.sql`, `load.sql` and table CSV files. See [db/README.md](db/README.md). An independently generated database is not asserted to be byte-identical to the original paper input.

## Run AQP, PM and shared execution

```bash
python revision/run.py --database data/tpcds.duckdb --output results/main
```

For a short check on one query:

```bash
python revision/run.py --database data/tpcds.duckdb --queries 13 --repeats 1 --output results/check
```

Alternatively, use an existing CSV export:

```bash
python revision/run.py --csv-dir db --output results/from_csv
```

Each output directory is new. `runs.csv` holds per-repeat error and oracle cost; `summary.csv` summarizes means and error percentiles. `aqp_traces.csv` records each sampling round. `shared_runs.csv` records the two outputs, the first completed strategy and the union of requested labels. `manifest.json` records inputs, defaults and completion status.

Undefined AVG estimates stay undefined. They are counted in `defined_runs` rather than silently replaced by zero. Oracle cost counts distinct rows, including PM training, confirmation and audit labels.

## Additional experiments and source files

Follow [revision/README.md](revision/README.md) for BARGAIN, Logistic Regression, XGBoost, sample-size and label-balance comparisons.

`experiments.py` and `TPC-DS_final.ipynb` contain the original estimator implementation and final notebook setup. Notebook outputs have been removed to keep the repository small. The other notebooks are retained as earlier analysis tools; use the revision runner for the current comparisons. Open notebooks with the working directory set to `TPC-DS/`. They require a CSV export in `db/` and may write their own result files.

Query preparation and oracle predicates are in [tpc-ds/](tpc-ds/README.md). Defaults copied from the final notebook are in [configs/](configs/README.md).
