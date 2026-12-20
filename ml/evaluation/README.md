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
- `per_label_metrics.csv`: one row for each of the 14 findings, including threshold and TP/FP/TN/FN counts.
- `confusion_matrix.csv`: compact per-finding confusion-matrix counts for error analysis.

Per-label metrics include positive/negative support, TP/FP/TN/FN counts, precision, recall/sensitivity, F1, specificity, accuracy, ROC-AUC, and average precision. ROC-AUC is left null when a label has no positive or no negative test examples. Average precision is left null when a label has no positive test examples.

Training now selects one F1-maximizing threshold per label from the validation split after the best checkpoint has been selected by validation loss. Those frozen thresholds are stored in `validation_thresholds` inside the checkpoint and applied once to the held-out test split. Labels without both positive and negative validation examples fall back to 0.5. The report records each label's threshold and the selection method.

ROC-AUC and average precision evaluate ranking across thresholds and do not depend on the selected operating threshold. The model's sigmoid outputs are uncalibrated scores, not clinical probabilities. F1-maximizing thresholds are research operating points that depend on the validation distribution; they are not clinical cutoffs.

Never use test metrics to tune the model or choose thresholds. Patient-level splits are required to reduce leakage.

This is an educational research workflow, not a diagnostic product. Results are not clinically validated and must not guide diagnosis or treatment.
