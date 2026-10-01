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
python revision/run.py --output results/cpu_evaluation
```

To evaluate one available pool:

```bash
python revision/run.py --models qwen3_8b_nothink --pipelines math --output results/math_check
```

See [revision/README.md](revision/README.md) for embedding comparisons, alternative regressors, paired metrics, repeated refits and timing.

## Option 2: generate and score new pools

Generation requires Linux, an NVIDIA GPU, a compatible CUDA driver, and enough memory for the chosen generator and reward model. The 32B model may require multiple GPUs. Use a separate environment from CPU embedding evaluation. Do not install vLLM into the CPU-only environment merely to replay saved JSON.

```bash
python -m venv .venv-generation
source .venv-generation/bin/activate
python -m pip install -r requirements-generation.txt
python src/fetch_general.py
```

The fetch command downloads a seeded instruction subset from [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) and records its dataset revision and selected indices. The subset is not asserted to match historical paper prompt IDs. Math and Code source datasets are fetched by their build scripts. Downloaded models and benchmark datasets retain their original access conditions and licenses. Llama access may require accepting the model license and authenticating with Hugging Face.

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

Raw candidate pools are written under `results/`; unified inputs are under `data_unified/`. Both are excluded from Git. Keep the generated pool and its metadata if you need later resampling to use exactly the same answers.

`src/auto_adaptive_layer.py` preserves the original PM entry point with portable paths. `configs/proxy.csv` supplies the original per-pool settings. `revision/run.py` adds strict input checks and saved split/selection artifacts. Historical plotting notebooks remain under [figures/](figures/README.md); the new runners do not depend on notebook outputs.
