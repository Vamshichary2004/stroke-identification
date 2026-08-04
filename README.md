The project uses the Brain Stroke CT-SCAN image dataset with the following structure:
```
Brain_Stroke_CT-SCAN_image/
├── Train/
│   ├── hemorrhagic/ (756 images)
│   └── ischaemic/ (1087 images)
├── Validation/
│   ├── hemorrhagic/ (78 images)
│   └── ischaemic/ (157 images)
└── Test/
    ├── hemorrhagic/ (multiple images)
    └── ischaemic/ (307 images)
```

## Installation
Install required dependencies:
```bash
pip install -r requirements.txt
```

### Step 1: Train the Models

**Recommended:** Use the optimized training script for fastest results:

```bash
python train_all_models_fast_verbose.py
```

### Step 2: Run the GUI Application

After training, launch the optimized GUI application:

```bash
python stroke_detection_gui_fast.py
```

## Model Output

The system classifies CT scan images into:
- **Hemorrhagic Stroke** (label 0)
- **Ischaemic Stroke** (label 1)

Both are stroke types, so the system detects stroke presence and identifies the type.