# Baseline Model

The first model is ResNet-18 with its final fully connected layer replaced by a 14-output linear layer.

- Output: 14 independent logits, one per finding.
- Loss: `BCEWithLogitsLoss`, appropriate for multi-label targets.
- Prediction scores: sigmoid applied to logits for reporting.
- Initial optimizer: Adam.
- Checkpoint selection: lowest validation loss.
- Metrics: micro/macro F1, macro precision/recall, and macro ROC-AUC when class variation permits.

This is an educational baseline, not a clinically validated model. A fixed 0.5 threshold is used only as an initial reporting baseline and must not be treated as a clinical decision threshold.
