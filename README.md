# xBD Disaster Damage Assessment

A Siamese neural network that compares pre-disaster and post-disaster satellite images
and classifies the damage of each building as **no damage, minor, major or destroyed**.
Includes an interactive Streamlit dashboard. Built as an Artificial Neural Networks
final project at SZABIST and trained on a laptop CPU.

## Dataset
[xBD / xView2](https://xview2.org/dataset): 2,799 training image pairs from 10 disaster
events and about 160,000 labelled buildings. Free for non-commercial research
(CC BY-NC-SA 4.0). **Not included** in this repository: register at xview2.org to download it.

## Method
- Each building is cut out of the pre and post image (64x64 crop).
- A shared pretrained ResNet18 encodes both crops. The features (pre, post and their
  absolute difference) go into a small dense classifier.
- Classes are balanced during training. Regularization: augmentation, dropout, weight
  decay, label smoothing, gradient clipping, cosine learning rate, early stopping.
- Training and validation are split by scene inside each disaster event.
- All model choices were made on the validation set. The test set was used once, at the end.

## Results
| Set | Accuracy | Macro-F1 |
|---|---|---|
| Validation (balanced, 4,000 buildings) | 0.757 | 0.756 |
| Test (balanced, 4,000 buildings) | 0.750 | 0.748 |

On the full test set (53,850 buildings, about 77% undamaged): accuracy 0.720, balanced
accuracy 0.741. Destroyed buildings are found best (recall 0.90). Minor damage is the
hardest class (F1 0.68), mostly confused with major damage.

## Limitations
- The model rates buildings whose outlines are given in the label files. It does not
  find buildings by itself.
- It was trained on balanced classes, so on real data (mostly undamaged buildings) it
  flags some undamaged buildings as damaged. `calibrate.py` can reduce this with a
  prior correction chosen on validation data.

## Main files
| File | Purpose |
|---|---|
| `prepare_crops.py` | Reads labels, splits scenes, cuts building crops |
| `train_crops.py` | Trains the Siamese ResNet18 and saves `best_model.pth` |
| `evaluate_test.py` | One-time test evaluation |
| `calibrate.py` | Optional false-alarm correction, tuned on validation only |
| `dashboard.py` | Streamlit dashboard |

## Run
```
pip install -r requirements.txt
python prepare_crops.py     # edit the DATA path at the top first
python train_crops.py
python evaluate_test.py     # run once, at the very end
python -m streamlit run dashboard.py
```
The dashboard needs `best_model.pth` in the project folder. Use the sidebar to choose
the data folder.

## Experimental code (not trained)
`dataset.py`, `model.py`, `train.py`, `evaluate.py`, `predict.py` and
`xbd_damage_assessment_kaggle.ipynb` implement a Siamese U-Net for full building
localization plus damage classification. It needs a GPU (about 5 hours per epoch on a
laptop CPU), so it was written but **not trained**. No results are reported for it.

## Acknowledgements
Gupta et al., "xBD: A Dataset for Assessing Building Damage from Satellite Imagery".
