# Offline checks

From the repository root:

```bash
python -m pip install -r requirements.txt
python tests/test_kernels.py
python tools/smoke_test.py
```

The tests check undefined AVG handling, sampling multiplicity and distinct-row accounting, the online plateau rule, label-cache access, shared-execution order invariance, PM branch identity, tied RM scores and complete token coverage in chunking. The smoke test also runs the command-line LLM evaluator on synthetic Math, Code and General pools.

The checks use synthetic data and do not require model downloads. GPU generation must be tested separately in the environment described in the LLM guide.
