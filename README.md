# Query-Centric Optimization of AI Workflows

via Approximate Query Processing and Proxy Models

This repository contains the code and experiments for our paper. Many modern AI
workflows — from LLM post-training pipelines to agentic reasoning tasks — can be
expressed as declarative queries whose expensive predicate is evaluated by a
large model or reward function. We show that two classical database techniques
substantially reduce the number of expensive model invocations **without**
modifying the underlying models or pipelines:

- **Strategy AQP** — treats the workflow as an [online aggregation]
  problem: progressively sample records, maintain a running aggregate estimate
  with a confidence interval, and terminate early once it stabilizes within a
  user-specified error bound.
- **Strategy PM** — trains a lightweight, CPU-resident decision tree on a small
  set of oracle-labeled examples to pre-filter records whose outcome can be
  predicted with high confidence, routing only uncertain records to the
  expensive model.

## Repository layout

```
TPC-DS/    AQP and proxy-model experiments on TPC-DS aggregate queries
LLM/       Both strategies on real LLM post-training pipelines
           (math reasoning, instruction following, code generation)
```

### `TPC-DS/`

Evaluates **Strategy AQP** and **Strategy PM** on eight representative TPC-DS
queries (Q7, 13, 50, 52, 53, 54, 55, 56) spanning SUM / AVG / COUNT aggregates,
where the expensive predicate is evaluated by an ML classifier.

- `TPC-DS_S1.ipynb`, `TPC-DS_S2.ipynb`, `TPC-DS_S2_S1_Hybrid.ipynb` — the AQP,
  proxy-model, and hybrid strategy notebooks.
- `TPC-DS_Comparison_Plots.ipynb`, `TPC-DS_final.ipynb` — result plots.
- `adaptivelayer.py`, `tree.py`, `experiments.py` — supporting code.
- `db/` — DuckDB schema/load scripts (table data is generated locally; see
  [`TPC-DS/db/README.md`](TPC-DS/db/README.md)).
- `tpc-ds/<q>/` — per-query SQL, predicates, and result summaries.

### `LLM/`

Applies both strategies to best-of-N reward-model selection in LLM post-training
across three domains (GSM8K math, UltraFeedback instruction following,
HumanEval+/MBPP code) and four generator models. See
[`LLM/README.md`](LLM/README.md) and [`LLM/docs/pipeline_spec.md`](LLM/docs/pipeline_spec.md)
for full details and reproduction steps.

## Results in brief

- On TPC-DS, Strategy AQP keeps aggregate error under 10% while reaching its
  adaptive stopping point at 10–15% of oracle calls under balanced distributions
  (an 85–90% reduction); Strategy PM reduces oracle calls by 60–70% on queries
  where sampling fails to converge.
- On LLM pipelines, Strategy AQP reaches its adaptive stopping point at 20–50%
  of oracle calls with <5% accuracy loss on structured math and code tasks, and
  Strategy PM reduces reward-model scoring time by up to **19×** with <10%
  accuracy loss.

## Citation

This repository is the official code for the paper *"Query-Centric Optimization
of AI Workflows via Approximate Query Processing and Proxy Models"* by Huayi
Wang, Jun Xu, and Gromit Yeuk-Yin Chan. Please cite the paper if you use
this code.
