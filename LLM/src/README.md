# Pipeline source

Run these scripts from `LLM/`. [The parent README](../README.md) gives the generation sequence and safety requirements.

`build_*_scored_data.py` generates candidates and evaluates them. `fetch_*.py` prepares benchmark prompts. `rescore_with_rm.py` replaces operational RM scores without regenerating text, and `build_unified_dataset.py` converts scored pools into a common JSON format.

`auto_adaptive_layer.py` is the original PM selector; `fast_feature_extractor.py` provides structural features. For strict input validation, repeated evaluation and saved selection identities, use `../revision/run.py`.

`compute_rmk.py` computes best-of-k curves from raw scored JSON. Run it with `--help` to select the score and evaluation fields. For General, both fields must refer to the operational UltraRM score. Do not use Math/Code correctness as the ranking score.
