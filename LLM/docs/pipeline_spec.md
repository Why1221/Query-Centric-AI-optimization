# PM pipeline specification

The canonical PM implementation is `src/auto_adaptive_layer.py`. The portable evaluation driver is `revision/run.py`.

## Inputs and targets

Each prompt has 32 candidate responses. A response stores its text, operational RM `score` and evaluation value `accuracy`. Math/Code evaluation values are binary correctness. General uses UltraRM for both fields, so its reported quality is RM utility.

The proxy learns RM scores from response text. Correctness labels are used for reporting only. Per-pool training fractions and tree depths are frozen settings in `configs/proxy.csv`, not parameters learned automatically by the current run.

## Fit and select

The original split permutes prompt IDs with a fixed seed. All candidate rows belonging to a training prompt enter fitting. The decision tree predicts scores from 23 structural text features. The alternative regressors and embedding representations use the same prompt split and selection policy.

The policy chooses a strategy using the training RM-score mean and calibrates its thresholds from predictions on training prompts. General uses filtering without the variance gate. On Math/Code, the stronger-generator strategy also enables a variance gate.

For each test prompt, the gate returns a random candidate without RM scoring when the predicted score spread is below its threshold. Otherwise, the policy sends candidates passing the prediction threshold to the RM and selects their best RM score. If the filter is empty, it scores all candidates. Equal RM scores choose the first surviving candidate in original order.

The policy returns one answer. A proxy-ranked top-k shortlist would be a separate diagnostic, not the original cascade output.

## Costs and evaluation

PM's RM-call count includes scoring all training candidates plus the candidates actually scored on test prompts. Cached scores in the offline evaluator are charged as if requested by the policy. Feature extraction and proxy CPU time are recorded separately. A reduced RM-call count is not itself a measurement of end-to-end runtime.

Math/Code report selected-answer correctness and retention conditional on Full RM being correct. General reports RM utility and relative score difference. Exact candidate identity and tied-score agreement are separate from correctness. The paired sampling rows use the same test prompts; all-prompt curves are labeled separately.

Repeated selection, prompt resplitting with refitting, and new answer generation are distinct operations. The CPU runner never generates new answers.
