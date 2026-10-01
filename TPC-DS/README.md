# TPC-DS experiments

The experiments evaluate aggregate error and the number of distinct oracle rows requested by AQP and PM. Predicate labels are materialized by the provided SQL. The experiments replay those labels; they do not run or time a live upstream classifier.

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
python run.py --database data/tpcds.duckdb --output results/main
```

For a short check on one query:

```bash
python run.py --database data/tpcds.duckdb --queries 13 --repeats 1 --output results/check
```

Alternatively, use an existing CSV export:

```bash
python run.py --csv-dir db --output results/from_csv
```

Each output directory is new. `runs.csv` holds per-repeat error and oracle cost; `summary.csv` summarizes means and error percentiles. `aqp_traces.csv` records each sampling round. `shared_runs.csv` records the two outputs, the first completed strategy and the union of requested labels. `manifest.json` records inputs, defaults and completion status.

Undefined AVG estimates stay undefined. They are counted in `defined_runs` rather than silently replaced by zero. Oracle cost counts distinct rows, including PM training, confirmation and audit labels.

## Compare predictors and BARGAIN

```bash
python -m pip install -r requirements-baselines.txt
python run.py --database data/tpcds.duckdb --methods pm bargain --predictors dt logistic xgb --output results/baselines
```

BARGAIN is the external [BARGAIN implementation](https://github.com/ucbepic/BARGAIN), not a local replacement. The adapter uses `BARGAIN_A` with cached oracle labels and the same fitted predictions used by PM. Its row-accuracy target is converted from the full population to the remaining rows after training. Reported oracle cost includes training and BARGAIN calibration. Aggregate error is evaluated with the same metric for all methods; it is distinct from BARGAIN's row-accuracy target.

The requirements file pins upstream commit `3502b1a4ffa33ae5e5e99edecada8a127f222a58` and its archive checksum. Use this requirement, not the older `bargain==0.1.1` PyPI source, whose provider API differs.

The decision tree, standardized logistic regression and XGBoost use the same feature columns and training partitions. Each repeat refits the predictors. Changing the predictor does not change the PM routing or aggregate estimator.

## Vary the sample size

PM training size:

```bash
python run.py --database data/tpcds.duckdb --methods pm --train-pcts 5 10 15 20 --output results/pm_sample_size
```

AQP batch size:

```bash
python run.py --database data/tpcds.duckdb --methods aqp --batch-pcts 0.25 0.5 1 2 5 --fixed-draw-budget --output results/aqp_batch_size
```

For each batch size, `runs.csv` reports both the round-cap endpoint and the first qualifying online plateau. If no plateau occurs, the plateau policy reaches the cap. The full per-round trace is also saved. Batch size is the fraction drawn *in each round*, with replacement, not the cumulative fraction of distinct oracle rows. A smaller batch is not compared at the same total budget merely by using the same number of rounds.

`--fixed-draw-budget` adds a third endpoint that partitions the same draw stream into different batch sizes. It holds cumulative draws and the distinct oracle-row union fixed. The supplied batch sizes support this comparison; arbitrary sizes must divide the fixed budget.

## Shared labels

```bash
python run.py --database data/tpcds.duckdb --methods shared --output results/shared
```

The pilot's distinct labeled rows train PM. Both strategies use one label cache, and the strategy requiring fewer remaining oracle rows finishes first. Reversing the completion order must preserve both aggregate outputs and the final union cost; the runner checks this invariant. Pilot draw budgets and unique training-row counts are recorded separately.

## Label balance and noise

```bash
python run.py --database data/tpcds.duckdb --label-rates natural 0.3 0.5 --output results/label_balance
python run.py --database data/tpcds.duckdb --methods aqp pm --noise-rates 0 0.01 0.05 --output results/noise
```

Adjusted label populations are sensitivity tests, not the natural-label benchmark. Noise is a label-flip experiment and does not establish robustness to every type of upstream classifier error. The current runner compares estimators against the aggregate of the population supplied to them.

## Implementation

`run.py` runs the comparisons and saves results. `estimators.py` implements aggregate estimation and proxy fitting, while `shared.py` handles the shared label cache. `bargain_adapter.py` connects the experiments to the BARGAIN library.

## Files and notebooks

`experiments.py` provides the query settings and estimator helpers used by `run.py`. The notebooks provide interactive analysis and plotting. Open them with `TPC-DS/` as the working directory and prepare a CSV export as described in [db/README.md](db/README.md).

Query preparation and oracle predicates are in [tpc-ds/](tpc-ds/README.md). Shared defaults are in [configs/](configs/README.md).
