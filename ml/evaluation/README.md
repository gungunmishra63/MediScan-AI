# Held-out test evaluation

Run this only after training has selected a checkpoint using the validation split. The test split must remain untouched during model development and threshold selection.

From the repository root, with the NIH images and patient-level split CSVs available:

```bash
python -m ml.evaluation.evaluate_test_set \
  --splits-dir ml/data/splits \
  --image-root /path/to/nih/images \
  --checkpoint ml/artifacts/resnet18_best.pt \
  --output-dir ml/artifacts/evaluation
```

The script loads the saved ResNet-18 checkpoint, verifies its architecture and label order, runs inference on `test.csv` without gradients, and writes:

- `test_metrics.json`: run metadata, aggregate metrics, and all per-label metrics.
- `per_label_metrics.csv`: one row for each of the 14 findings.

Per-label metrics include positive/negative support, precision, recall/sensitivity, F1, specificity, accuracy, ROC-AUC, and average precision. ROC-AUC is left null when a label has no positive or no negative test examples. Average precision is left null when a label has no positive test examples.

The initial threshold is 0.5 for threshold-based metrics only. It is a reporting baseline, not a clinically meaningful cutoff. ROC-AUC and average precision evaluate ranking across thresholds. The model's sigmoid outputs are uncalibrated scores, not clinical probabilities.

Do not use test metrics to tune the model or choose thresholds. If threshold selection is needed for a research comparison, define the method on validation data first, freeze it, then evaluate once on the test set. Patient-level splits are required to reduce leakage.

This is an educational research workflow, not a diagnostic product. Results are not clinically validated and must not guide diagnosis or treatment.
