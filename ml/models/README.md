# Baseline Model

The first model is ResNet-18 with its final fully connected layer replaced by a 14-output linear layer.

- Output: 14 independent logits, one per finding.
- Loss: `BCEWithLogitsLoss`, appropriate for multi-label targets.
- Class imbalance: `pos_weight` is calculated from the training split only as negatives / positives for each label, then capped at 20 by default. This increases the loss contribution of rare positive labels without allowing extreme ratios to dominate training. Labels with no positive or no negative examples receive weight 1.0 because their ratio is undefined.
- Prediction scores: sigmoid applied to logits for reporting.
- Initial optimizer: Adam.
- Checkpoint selection: lowest validation loss.
- Metrics: micro/macro F1, macro precision/recall, and macro ROC-AUC when class variation permits.

The training command accepts `--max-pos-weight` to change the cap. The selected weights are recorded in both the model checkpoint and `training_history.json`. Weights are derived only from the training split; validation data is not used to calculate them.

A fixed 0.5 threshold is used only as an initial reporting baseline and must not be treated as a clinical decision threshold. This is an educational baseline, not a clinically validated model.
