# Query-Centric Optimization of AI Workflows

The repository contains the experiment code for *Query-Centric Optimization of AI Workflows via Approximate Query Processing and Proxy Models*. It evaluates oracle-call savings from sampling, proxy models, and shared labels in aggregate queries and reward-model selection.

## Start here

Use Python 3.10 or 3.11 on Linux. TPC-DS and RM evaluation with structural features run on CPU without model downloads. Embedding comparisons and answer generation require the additional dependencies and weights described in the workload guides.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/smoke_test.py
```

The smoke test uses synthetic inputs and checks the experiment code. It is not a paper benchmark.

## Repository guide

| Directory | Contents | Instructions |
| --- | --- | --- |
| `TPC-DS/` | Aggregate queries, AQP, PM, baselines and ablations | [TPC-DS guide](TPC-DS/README.md) |
| `LLM/` | Response generation, RM selection, embeddings and evaluation | [LLM guide](LLM/README.md) |
| `tools/` | Quick environment check with synthetic inputs | [Tool guide](tools/README.md) |
| `tests/` | Small estimator and selection checks | [Test guide](tests/README.md) |

Each experiment writes results to a new directory. Defaults are stored in the code and compact configuration files. Use `--help` for optional settings.

## Data and reproducibility

The repository contains code, SQL, configurations and instructions, not TPC-DS table data, generated responses, model weights or feature caches. Generate these inputs using the subdirectory guides. The TPC-DS runner also accepts an existing CSV export; the LLM runner accepts existing scored response pools.

A rerun on regenerated data reproduces the procedure, not necessarily the exact paper numbers. LLM generation is stochastic, and dataset or model versions can change outputs. Exact numerical replay needs the same ordered input pools and configurations. Runs record input hashes, splits and versions so that these conditions can be checked.

Code-task generation executes model-produced Python. Run that stage in a disposable, isolated environment without credentials or access to private files. A subprocess timeout is not a security sandbox. CPU replay of existing JSON pools does not execute candidate text.

## Citation and licenses

Please cite *Query-Centric Optimization of AI Workflows via Approximate Query Processing and Proxy Models*, by Huayi Wang, Jun Xu, and Gromit Yeuk-Yin Chan, when using this artifact.

The project code uses the [MIT license](LICENSE). Downloaded datasets, model weights and BARGAIN remain subject to their own licenses.
