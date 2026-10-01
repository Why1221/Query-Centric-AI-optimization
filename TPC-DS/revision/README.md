# TPC-DS comparisons and ablations

Run these commands from `TPC-DS/` after preparing a database. All predictors, including BARGAIN's proxy, run on CPU. The runner uses one CPU thread.

## Compare predictors and BARGAIN

```bash
python -m pip install -r revision/requirements-baselines.txt
python revision/run.py --database data/tpcds.duckdb --methods pm bargain --predictors dt logistic xgb --output results/baselines
```

BARGAIN is the external [BARGAIN implementation](https://github.com/ucbepic/BARGAIN), not a local replacement. The adapter uses `BARGAIN_A` with cached oracle labels and the same fitted predictions used by PM. Its row-accuracy target is converted from the full population to the remaining rows after training. Reported oracle cost includes training and BARGAIN calibration. Aggregate error is evaluated with the same metric for all methods; it is distinct from BARGAIN's row-accuracy target.

The requirements file pins upstream commit `3502b1a4ffa33ae5e5e99edecada8a127f222a58` and its archive checksum. All nine Python files at that commit match the research baseline snapshot. Use this requirement, not the older `bargain==0.1.1` PyPI source, whose provider API differs.

The decision tree, standardized logistic regression and XGBoost use the same feature columns and training partitions. Each repeat refits the predictors. Changing the predictor does not change the PM routing or aggregate estimator.

## Vary the sample size

PM training size:

```bash
python revision/run.py --database data/tpcds.duckdb --methods pm --train-pcts 5 10 15 20 --output results/pm_sample_size
```

AQP batch size:

```bash
python revision/run.py --database data/tpcds.duckdb --methods aqp --batch-pcts 0.25 0.5 1 2 5 --fixed-draw-budget --output results/aqp_batch_size
```

For each batch size, `runs.csv` reports both the round-cap endpoint and the first qualifying online plateau. If no plateau occurs, the plateau policy reaches the cap. The full per-round trace is also saved. Batch size is the fraction drawn *in each round*, with replacement, not the cumulative fraction of distinct oracle rows. A smaller batch is not compared at the same total budget merely by using the same number of rounds.

`--fixed-draw-budget` adds a third endpoint that partitions the same draw stream into different batch sizes. It holds cumulative draws and the distinct oracle-row union fixed. The supplied batch sizes support this comparison; arbitrary sizes must divide the fixed budget.

## Shared labels

```bash
python revision/run.py --database data/tpcds.duckdb --methods shared --output results/shared
```

The pilot's distinct labeled rows train PM. Both strategies use one label cache, and the strategy requiring fewer remaining oracle rows finishes first. Reversing the completion order must preserve both aggregate outputs and the final union cost; the runner checks this invariant. Pilot draw budgets and unique training-row counts are recorded separately.

## Label balance and noise

```bash
python revision/run.py --database data/tpcds.duckdb --label-rates natural 0.3 0.5 --output results/label_balance
python revision/run.py --database data/tpcds.duckdb --methods aqp pm --noise-rates 0 0.01 0.05 --output results/noise
```

Adjusted label populations are sensitivity tests, not the natural-label benchmark. Noise is a label-flip experiment and does not establish robustness to every type of upstream classifier error. The current runner compares estimators against the aggregate of the population supplied to them.

## Implementation

`core.py` contains estimators and predictor helpers extracted from the research scripts. `shared.py` contains cache accounting. `bargain_adapter.py` adapts the external library. `run.py` provides portable I/O and writes new results without reading old result directories. Source hashes and extracted function names are listed in the root `SOURCE_PROVENANCE.json`.
