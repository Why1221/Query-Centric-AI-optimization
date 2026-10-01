# Reward-model selection experiments

The pipeline generates candidate answers, scores them once with a reward model, and replays selection policies on the saved pools. CPU evaluation does not need to generate new answers or reload a reward model.

Run commands below from `LLM/`.

## Option 1: evaluate existing scored pools

Use the CPU environment from the root README. Arrange inputs as:

```text
data_unified/
  qwen3_8b_nothink/{math,code,general}.json
  llama31_8b/{math,code,general}.json
  mistral7b_v03/{math,code,general}.json
  qwen3_32b_nothink/{math,code,general}.json
```

Each file is a JSON list. Each prompt has a `prompt` string and 32 `responses`. A response has `text`, a finite operational RM `score`, and `accuracy`. For Math and Code, `accuracy` is binary correctness; for General, it is the same continuous operational RM score. See [the pipeline specification](docs/pipeline_spec.md).

```bash
python run.py --output results/cpu_evaluation
```

To evaluate one available pool:

```bash
python run.py --models qwen3_8b_nothink --pipelines math --output results/math_check
```

See [CPU evaluation](#cpu-evaluation) below for paired metrics and repeated refits. The following sections also cover alternative regressors, embeddings and timing.

## Option 2: generate and score new pools

Generation requires Linux, an NVIDIA GPU, a compatible CUDA driver, and enough memory for the chosen generator and reward model. The 32B model may require multiple GPUs. Use a separate environment from CPU embedding evaluation. Do not install vLLM into the CPU-only environment merely to replay saved JSON.

```bash
python -m venv .venv-generation
source .venv-generation/bin/activate
python -m pip install -r requirements-generation.txt
python src/fetch_general.py
```

The fetch command downloads a seeded instruction subset from [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) and records its dataset version and selected indices. The subset is not asserted to match historical paper prompt IDs. Math and Code source datasets are fetched by their build scripts. Downloaded models and benchmark datasets retain their original access conditions and licenses. Llama access may require accepting the model license and authenticating with Hugging Face.

Before running Code generation, use a disposable environment with no credentials or private mounts. The test executor runs generated Python with a timeout, but does not isolate filesystem or network access. Pre-download required weights and datasets, then disable network access for generated-code execution. Do not run these scripts directly on a sensitive workstation.

Within that isolated environment, the following wrappers build the four generators' pools:

```bash
bash run_all_qwen3_n32_nothink.sh
bash run_all_llama31_n32.sh
bash run_all_mistral7b_n32.sh
bash run_all_qwen3_32b_n32.sh
bash run_rescore_and_unify.sh
```

The wrappers run Math, HumanEval+, MBPP and General sequentially. They use the active Python environment by default. Set `TENSOR_PARALLEL_SIZE` to the GPU count when needed. Small trial runs can use `MAX_PROMPTS`; keep the candidate count unchanged for the fixed-pool evaluator.

The final script rescores all Math and Code responses with `Skywork/Skywork-Reward-V2-Qwen3-8B`, then builds `data_unified/`. It changes scores, not candidate text, and makes a `.bak` copy before the first score replacement. General uses `openbmb/UltraRM-13b` scores produced by the General build step. Do not evaluate Math inputs with missing RM scores.

For a single generator, run its wrapper, then rescore its Math and Code JSON files with `src/rescore_with_rm.py --inputs ... --rm-model Skywork/Skywork-Reward-V2-Qwen3-8B --no-flash-attn`. Finally run `python src/build_unified_dataset.py --models MODEL_TAG`. The four-generator rescore wrapper expects all four generators' inputs.

## Outputs and source

Raw candidate pools are written under `results/`; unified inputs are under `data_unified/`. Keep the generated pool and its metadata if you need later resampling to use exactly the same answers.

`run.py` evaluates all methods and saves split and selection records. It uses the PM policy in `src/auto_adaptive_layer.py` and the settings in `configs/proxy.csv`. The source modules are described in [src/README.md](src/README.md). Plotting notebooks are under [figures/](figures/README.md), and the runner does not depend on their saved outputs.

## CPU evaluation

```bash
python run.py --output results/pm
python run.py --repeats 20 --refit --output results/refits
```

Without `--refit`, repeats keep the original split and fitted policy fixed while changing selection randomness. With `--refit`, each repeat changes the prompt split and refits the proxy. Neither mode regenerates prompts or responses. Defaults are in `configs/proxy.csv`; thresholds are calibrated on the training prompts only.

All paired rows in `runs.csv` use the same test prompts. `pm` is the original cascade, including its zero-RM random selection branch. `full_rm` scores every candidate. `sampling_stop` implements the online stopping rule. `sampling_matched_inference` matches PM's test-time RM-call budget, not its training-inclusive cost.

PM's `rm_call_fraction` includes training and test scoring. Other policies' fractions are test-only; `cost_scope` makes the difference explicit. These call fractions are not end-to-end runtime measurements. `fit_seconds` and `predict_seconds` are CPU proxy measurements.

## Predictors and representations

```bash
python -m pip install xgboost==3.1.2
python run.py --predictors dt ridge xgb --output results/predictors
```

For the CPU embedding baselines, install the separate dependencies and download the pinned weights:

```bash
python -m pip install -r requirements-embeddings.txt
python prepare_models.py
python run.py --representations structural minilm nomic --predictors dt ridge xgb --output results/embeddings
```

The predictors all learn continuous RM scores, not correctness labels. DT is the original decision-tree regressor, Ridge is standardized linear regression, and XGBoost is a tree ensemble. Structural features come from the original feature extractor.

MiniLM uses its 256-token input limit. Nomic covers all response tokens, splitting only responses exceeding its context limit and combining their chunk embeddings. Both encoders run on CPU. Model versions and Nomic code hashes are pinned in `prepare_models.py`. Inspect the downloaded Nomic Python implementation before using it; downloading does not execute it.

Feature extraction in a full experiment can take much longer than fitting the proxy. The runner writes feature and model-load timings separately. Use the controlled command below for comparisons on the same texts.

## Controlled feature timing

```bash
python benchmark_features.py --input data_unified/qwen3_8b_nothink/math.json --output results/feature_timing
```

The benchmark uses the same seeded text subset for every representation, with resident models and fresh extraction. It includes tokenization, excludes model loading and file I/O, and rotates measurement order. `timing_runs.csv` retains each measurement; `timing_summary.csv` reports its range and median. These subset timings are not full-workflow runtimes. To check only structural extraction without downloads, add `--representations structural`.

## Result files and interpretation

- `runs.csv`: per-policy quality, RM calls, exact top-1 identity agreement and tied-score agreement. Math/Code correctness retention is conditional on Full RM being correct. General reports the relative difference of mean selected RM scores.
- `sampling_curves.csv`: sampled best-of-k curves. `population=test` is paired with PM; `population=all` is the original all-prompt view. Do not treat these as the same population.
- `*.npz`: training/test prompt IDs, predictions, selected candidate IDs, branch names, RM calls and thresholds. Candidate IDs are original positions within the prompt; equal scores choose the smallest ID.
- `manifest.json`: input hashes, prompt counts, software versions, configuration hash and completion status.

The `accuracy` field is a schema name, not a correctness claim for General. RM-score quality, answer identity agreement and task correctness measure different properties. Duplicate prompt records are reported, not silently removed from the original split.

The evaluation runner reads scored pools directly. GPU candidate generation is a separate workflow, not part of CPU replay.
