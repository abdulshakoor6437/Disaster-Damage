# Separate validation of localization and damage classification

No test-set evaluation was run. `best_model.pth` and `test_results.json` were left unchanged.

## Building localization

The official xView2 localization checkpoint was run on CPU against one scene from each of the ten events in the existing `outputs/val_split.json` validation split. Detection contours were compared with the corresponding pre-disaster xBD outlines using one-to-one polygon mask IoU matching at 0.50.

| Measure | Result |
|---|---:|
| Validation scenes | 10 (one per event) |
| Ground-truth buildings | 1,244 |
| Predicted polygons | 1,297 |
| Matches at IoU ≥ 0.50 | 634 |
| Precision | 0.489 |
| Recall | 0.510 |
| F1 | 0.499 |
| Mean IoU of matched polygons | 0.670 |
| Mean CPU time per scene | 16.3 s |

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

A second, naturally imbalanced view over the same ten scenes contained 1,145 labeled supplied-outline buildings: accuracy 0.7738, balanced accuracy 0.7809, macro-F1 0.3634. Class supports were `[1107, 12, 7, 19]`, so this small scene subset has very little minor- and major-damage support and its macro-F1 is not comparable to the balanced validation measure.

## Reading the results

The detector's 0.510 recall means roughly half of the ground-truth building instances in this subset did not match an output polygon at the chosen threshold. The 0.7468 balanced classifier macro-F1 applies only to supplied outlines. These values answer separate questions and must not be combined into a single automatic-pipeline score.
