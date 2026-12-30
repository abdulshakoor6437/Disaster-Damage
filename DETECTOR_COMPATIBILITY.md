# Official xView2 localization compatibility

## Runtime and published weights

- The official [DIUx-xView xView2 baseline](https://github.com/DIUx-xView/xView2_baseline) localization checkpoint was fetched from its v1.0 release and saved as `detector_weights/xview2_localization.h5` (69,237,143 bytes). Its contents are a Chainer NPZ checkpoint despite the `.h5` extension.
- Its published CPU path uses a Chainer U-Net, reads the pre-disaster image, applies the baseline mean, and writes `features.xy` polygons in pixel-coordinate WKT.
- The baseline was exercised on CPU in Python 3.11.9 with Chainer 7.8.1 and the existing NumPy 2.4.6/OpenCV environment. A compatibility shim restores the removed `np.sctypes` lookup expected by this legacy Chainer release. The Windows-only unused `resource` import and the optional `imantics` wrapper were not needed in the application adapter; the adapter uses the same OpenCV contour extraction and simplification method.

## Single-scene CPU run

On `hurricane-florence_00000095_pre_disaster.png` (1024×1024):

- CPU localization completed in 18.4 seconds.
- Peak working set was 5,678 MiB.
- The output contained 35 separate building polygons with pixel-coordinate WKT.

The output was then passed through the dashboard's existing crop and damage-classification function. The classifier checkpoint, architecture, class order, 64×64 crop size, and preprocessing were left unchanged.

## Integration

`building_detector.py` and `xview2_unet.py` contain the detector adapter and the upstream U-Net definition. Weights and the baseline mean are in `detector_weights/`. Streamlit exposes automatic detection in upload mode and draws a separate cyan detection-outline overlay. The default sample-scene path and the supplied-JSON upload mode remain available.

See `VALIDATION_REPORT.md` for separate detector and classifier validation measurements. The original balanced test results remain unchanged and do not describe the new automatic-detection pipeline.
