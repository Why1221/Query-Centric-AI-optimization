# CPU evaluation and baselines

Run commands from `LLM/`. Use scored pools prepared as described in [the parent README](../README.md).

## Original PM and sampling

```bash
python revision/run.py --output results/pm
python revision/run.py --repeats 20 --refit --output results/refits
```

Without `--refit`, repeats keep the original split and fitted policy fixed while changing selection randomness. With `--refit`, each repeat changes the prompt split and refits the proxy. Neither mode regenerates prompts or responses. Defaults are in `configs/proxy.csv`; thresholds are calibrated on the training prompts only.

All paired rows in `runs.csv` use the same test prompts. `pm` is the original cascade, including its zero-RM random selection branch. `full_rm` scores every candidate. `sampling_stop` implements the online stopping rule. `sampling_matched_inference` matches PM's test-time RM-call budget, not its training-inclusive cost.

PM's `rm_call_fraction` includes training and test scoring. Other policies' fractions are test-only; `cost_scope` makes the difference explicit. These call fractions are not end-to-end runtime measurements. `fit_seconds` and `predict_seconds` are CPU proxy measurements.

## Predictors and representations

```bash
python -m pip install xgboost==3.1.2
python revision/run.py --predictors dt ridge xgb --output results/predictors
```

For the CPU embedding baselines, install the separate dependencies and download the pinned weights:

```bash
python -m pip install -r revision/requirements-embeddings.txt
python revision/prepare_models.py
python revision/run.py --representations structural minilm nomic --predictors dt ridge xgb --output results/embeddings
```

The predictors all learn continuous RM scores, not correctness labels. DT is the original decision-tree regressor, Ridge is standardized linear regression, and XGBoost is a tree ensemble. Structural features come from the original feature extractor.

MiniLM uses its 256-token input limit. Nomic covers all response tokens, splitting only responses exceeding its context limit and combining their chunk embeddings. Both encoders run on CPU. Model revisions and Nomic code hashes are pinned in `prepare_models.py`. Inspect the downloaded Nomic Python implementation before using it; downloading does not execute it. Weights and feature outputs must remain out of Git.

Feature extraction in a full experiment can take much longer than fitting the proxy. The runner writes feature and model-load timings separately. Use the controlled command below for comparisons on the same texts.

## Controlled feature timing

```bash
python revision/benchmark_features.py --input data_unified/qwen3_8b_nothink/math.json --output results/feature_timing
```

The benchmark uses the same seeded text subset for every representation, with resident models and fresh extraction. It includes tokenization, excludes model loading and file I/O, and rotates measurement order. `timing_runs.csv` retains each measurement; `timing_summary.csv` reports its range and median. These subset timings are not full-workflow runtimes. To check only structural extraction without downloads, add `--representations structural`.

## Result files and interpretation

- `runs.csv`: per-policy quality, RM calls, exact top-1 identity agreement and tied-score agreement. Math/Code correctness retention is conditional on Full RM being correct. General reports the relative difference of mean selected RM scores.
- `sampling_curves.csv`: sampled best-of-k curves. `population=test` is paired with PM; `population=all` is the original all-prompt view. Do not treat these as the same population.
- `*.npz`: training/test prompt IDs, predictions, selected candidate IDs, branch names, RM calls and thresholds. Candidate IDs are original positions within the prompt; equal scores choose the smallest ID.
- `manifest.json`: input hashes, prompt counts, software versions, configuration hash and completion status.

The `accuracy` field is a schema name, not a correctness claim for General. RM-score quality, answer identity agreement and task correctness measure different properties. Duplicate prompt records are reported, not silently removed from the original split.

The new entry points reuse the research experiment kernels but do not import old result folders or reviewer documents. Full GPU candidate generation is a separate workflow, not part of CPU replay.
