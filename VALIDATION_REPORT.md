# Separate validation and fine-tuning results

The trained classifier's balanced test result was 75.0% accuracy and 0.748 macro-F1. The separate 185-scene image-only test sample had 47.1% polygon recall, with 37.3% of real labeled buildings found and correctly rated. The detector fine-tuning comparisons below are validation-only; those trials did not change `best_model.pth` or `test_results.json`.

## Building localization

The official xView2 localization checkpoint was run on CPU against one scene from each of the ten events in the existing `outputs/val_split.json` validation split. Detection contours were compared with the corresponding pre-disaster xBD outlines using one-to-one polygon mask IoU matching at 0.50.

| Checkpoint | Ground truth | Predicted | Matches at IoU ≥ 0.50 | Precision | Recall | F1 | Mean matched IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official baseline | 1,244 | 1,297 | 634 | 0.489 | 0.510 | 0.499 | 0.670 |
| Fine-tuned candidate v1 | 1,244 | 1,287 | 597 | 0.464 | 0.480 | 0.472 | 0.673 |
| Fine-tuned candidate v2 | 1,244 | 1,223 | 578 | 0.473 | 0.465 | 0.469 | 0.671 |
| Fine-tuned full-split candidate v3 | 1,244 | 1,262 | 555 | 0.440 | 0.446 | 0.443 | 0.680 |

Three separate fine-tuning trials started from the official checkpoint and used only `outputs/train_split.json`; validation scenes were excluded from gradient updates. Trial v1 used 176 usable scenes, 256-pixel building-centered patches, batch size 2, learning rate 1e-5, and 94 updates (about 20 minutes on CPU). Trial v2 used 814 usable scenes across all ten events, 128-pixel patches, batch size 4, learning rate 5e-6, and 227 updates (about 22 minutes). The full-split v3 trial selected all 2,379 training scenes; 1,945 had usable building polygons and 434 empty-outline scenes were skipped. It used 128-pixel patches, batch size 4, learning rate 2e-6, and 587 updates (about 53 minutes on CPU). The 420-scene validation split was excluded from training.

None of the candidates improved the held-out subset. The best F1 remained the official baseline at 0.499, so the dashboard continues to use the original official detector weights. All candidate checkpoints and their training/validation summaries are retained under separate filenames for review. The full-split v3 candidate has higher mean IoU among matched polygons, but lower precision, recall, and F1, so it is not an overall localization improvement.

This is a ten-scene validation subset, not the full 420-scene validation split. It shows that detector misses and extra/fragmented polygons remain material; the automatic pipeline must not be described using classifier-only accuracy.

## Damage classification on supplied outlines

The frozen Siamese ResNet18 was evaluated separately on a deterministic, balanced 4,000-crop sample from `cache_val_full.npz`, with 1,000 supplied-outline crops per damage class. Accuracy was 0.7488 and macro-F1 was 0.7468. The confusion matrix below is in `no-damage`, `minor-damage`, `major-damage`, `destroyed` order, with true labels as rows and predictions as columns:

```text
[[723, 101,  94,  82],
 [ 63, 620, 241,  76],
 [ 32, 134, 732, 102],
 [ 20,  13,  47, 920]]
```

This balanced crop result measures damage classification when building outlines are supplied. It does not include localization misses.

A naturally imbalanced view over the same ten scenes contained 1,145 labeled supplied-outline buildings: accuracy 0.7738, balanced accuracy 0.7809, macro-F1 0.3634. Class supports were `[1107, 12, 7, 19]`, so this small scene subset has little minor- and major-damage support and its macro-F1 is not comparable to the balanced validation measure.

## Reading the results

The detector's baseline recall was about 0.510 on this subset, while the classifier's balanced validation macro-F1 was 0.7468 on supplied outlines. These answer separate questions. Fine-tuning on the full available training split still did not improve the baseline on this validation subset. The classifier weights and original test results were not changed during these trials; its separate test evaluation is summarized above.
