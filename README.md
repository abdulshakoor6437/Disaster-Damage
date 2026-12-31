# xBD Building Damage Assessment

This project compares satellite images from before and after a disaster and predicts building damage as no damage, minor damage, major damage, or destroyed. The Streamlit dashboard includes bundled sample scenes and supports uploaded scenes with supplied xBD outlines. Automatic building detection is available only in a local installation with the detector files and optional dependencies.

## How it works

Each building outline is used to crop 64×64 regions from the pre- and post-disaster images. A shared Siamese ResNet18 encodes both crops, and a classifier predicts the damage class. The classifier rates the buildings in the supplied outlines; it does not locate buildings by itself.

## Dataset

The model was developed with the [xBD dataset](https://xview2.org/dataset), released for non-commercial use under **CC BY-NC-SA 4.0**. The dataset is not included in this repository. Please download it from the official source and follow its terms. Credit: Gupta et al., [“xBD: A Dataset for Assessing Building Damage from Satellite Imagery”](https://arxiv.org/abs/1911.09296).

## Results

| Evaluation | Accuracy | Balanced accuracy | Macro-F1 | Localization precision | Localization recall | Localization F1 |
|---|---:|---:|---:|---:|---:|---:|
| Classifier, balanced test crops | 75.0% | — | 0.748 | — | — | — |
| Classifier, all test buildings | 72.0% | 74.1% | — | — | — | — |
| Image-only pipeline, 185-scene test sample | 78.7% on matched buildings | — | — | 68.1% | 47.1% | 55.7% |

On the 185-scene image-only sample, **37.3% of real labeled buildings were both detected and assigned the correct damage class**. The image-only sample is not the full test set. The classifier and image-only pipeline results use different evaluation scopes.

## Limitations

- The hosted demo uses sample scenes and supplied building outlines. Automatic building detection runs locally only.
- On the 185-scene test sample, the automatic detector found 47.1% of real building polygons at IoU ≥ 0.50. It misses about half of buildings, with lower recall in dense areas, so detected building counts are undercounts.
- Damage percentages describe the buildings the pipeline detects; they do not repair missed buildings.
- Training was run on a laptop CPU.
- The test set was used for two systems: the classifier evaluation and the image-only pipeline sample. These results should not be treated as an untouched, single final benchmark.

## Credits

- xBD dataset and paper: Gupta et al., [CVPR Workshops 2019](https://arxiv.org/abs/1911.09296), dataset terms [CC BY-NC-SA 4.0](https://xview2.org/dataset).
- Official xView2 baseline localization model: [DIUx-xView/xView2_baseline](https://github.com/DIUx-xView/xView2_baseline). Its repository lists the **BSD-3-Clause** license in [`LICENSE.md`](https://github.com/DIUx-xView/xView2_baseline/blob/master/LICENSE.md).

## Live demo

The source is available in the [Disaster-Damage GitHub repository](https://github.com/abdulshakoor6437/Disaster-Damage). No hosted Streamlit demo URL is configured here. The local dashboard opens with bundled sample scenes; automatic building detection requires local detector files.

## Run locally

The dashboard needs `best_model.pth` in the project folder. The bundled `sample_data` folder is used by default.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

For local automatic building detection, install the detector-only packages and place the official checkpoint and mean file in `detector_weights/`:

```powershell
python -m pip install -r requirements-local.txt
```

The separate Siamese U-Net files are untrained experimental code; the dashboard uses the Siamese ResNet18 classifier described above.
