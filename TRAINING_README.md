# Training Summary — Brain Stroke CT Scan Classifier

Short summary of the training pipeline used in `train_all_models_fast_verbose.py`.

## Overview
- Binary classification: Hemorrhagic (0) vs Ischaemic (1)
- End-to-end EfficientNetB0 fine-tuned head + classical ML models on extracted features

## Quick requirements
- Python 3.8+ with packages from `requirements.txt` (TensorFlow, scikit-learn, OpenCV, numpy, etc.)

## How to run
From project root:

```bash
python train_all_models_fast_verbose.py
```

## High-level training steps

1. Load EfficientNetB0 (pretrained on ImageNet) as a feature extractor; freeze early layers and leave last 20 trainable for fine-tuning.

2. Load images from `Brain_Stroke_CT-SCAN_image/Train`, `/Validation`, `/Test` (subfolders: `Hemorrhagic`, `Ischaemic`). Images read in grayscale and resized to 224×224.

3. Heavily augment the minority class using `ImageDataGenerator` (rotation, shifts, shear, zoom, flips, brightness). The script uses a 4× augmentation factor.

4. Convert grayscale images to 3-channel RGB and apply `efficientnet.preprocess_input`.

5. Compute class weights with `sklearn.utils.class_weight.compute_class_weight` and pass to Keras `fit` to mitigate imbalance.

6. Build an end-to-end model: EfficientNetB0 base → Dense(512)→BN→Dropout(0.5)→Dense(256)→BN→Dropout(0.4)→Dense(128)→Dropout(0.3)→Dense(1,sigmoid).

7. Train with `Adam(lr=1e-4)`, `binary_crossentropy`, metrics `accuracy` + `AUC`. Callbacks: `EarlyStopping` (val_accuracy, patience=10), `ReduceLROnPlateau` (val_loss), `ModelCheckpoint`.

8. Evaluate on the test set (accuracy, confusion matrix, per-class accuracy). The Keras model is saved to `saved_models_optimized/optimized_model.keras`.

9. Extract features from the trained network (layer before dense head) and train classical ML models: Random Forest, SVM, Logistic Regression. Save them to `saved_models_optimized/ml_models.pkl`.

## Outputs
- `saved_models_optimized/optimized_model.keras` — trained Keras model
- `saved_models_optimized/config.pkl` — training metadata (img_size, results, history)
- `saved_models_optimized/ml_models.pkl` — pickled RF, SVM, Logistic Regression
