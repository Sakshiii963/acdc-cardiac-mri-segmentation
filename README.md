# ACDC Cardiac MRI Segmentation — U-Net vs Ret-UNet

A Computer Vision project for **multi-class semantic segmentation** of cardiac MRI slices from the **ACDC (Automatic Cardiac Diagnosis Challenge)** dataset.

The objective is to segment each 2D cardiac MRI slice into four anatomical classes:

| Label | Structure       |
| ----- | --------------- |
| 0     | Background      |
| 1     | Right Ventricle |
| 2     | Myocardium      |
| 3     | Left Ventricle  |

This project implements and compares two segmentation architectures:

* **U-Net** — the standard encoder–decoder architecture with skip connections.
* **Ret-UNet** — an enhanced U-Net incorporating Retention Blocks with deep supervision to better capture long-range spatial dependencies.

---

## Dataset

This project uses the **ACDC (Automated Cardiac Diagnosis Challenge)** cardiac MRI dataset.

To keep the repository lightweight and comply with dataset licensing, the following are **not included** in this repository:

* Raw ACDC dataset
* Preprocessed image slices
* Train/Validation/Test split
* Trained model checkpoints

Download the dataset from the official ACDC Challenge website before running the preprocessing pipeline.

---

## Pipeline Overview

```
Raw ACDC Dataset (.nii.gz)
        │
        ▼
preprocess_acdc.py
        │
        ▼
Processed 2D PNG slices
        │
        ▼
acdc_data_pipeline.py
        │
        ▼
Train / Validation / Test Split
        │
        ▼
U-Net / Ret-UNet Training
        │
        ▼
Evaluation using Dice Score and HD95
```

---

## Project Structure

```
.
├── acdc_segmentation.ipynb      # Colab notebook
├── acdc_data_pipeline.py        # Dataset preparation and splitting
├── preprocess_acdc.py           # NIfTI to PNG preprocessing
├── train_acdc_unet.py           # U-Net training script
├── train_acdc_ret_unet.py       # Ret-UNet training script
├── losses.py                    # Dice + Cross Entropy loss
├── metrics.py                   # Evaluation metrics
├── models/
│   ├── unet.py
│   ├── ret_unet.py
│   └── ret_block.py
├── README.md
└── .gitignore
```

---

## Preprocessing

The preprocessing script converts 3D cardiac MRI volumes into 2D slices suitable for semantic segmentation.

Steps performed:

* Read NIfTI (`.nii.gz`) MRI volumes
* Extract axial slices
* Resize images to **256 × 224**
* Normalize intensity values
* Remove slices with empty masks
* Save paired image-mask PNG files

Run:

```bash
python preprocess_acdc.py
```

---

## Dataset Preparation

The processed slices are automatically divided into:

* Training Set (70%)
* Validation Set (15%)
* Test Set (15%)

using a fixed random seed for reproducibility.

Run:

```bash
python acdc_data_pipeline.py
```

---

## Model Training

### U-Net

Train the baseline U-Net using:

```bash
python train_acdc_unet.py --epochs 30 --batch-size 4 --lr 0.001
```

### Ret-UNet

Train Ret-UNet with deep supervision:

```bash
python train_acdc_ret_unet.py --epochs 30 --batch-size 4 --lr 0.01 --prepare-data
```

---

## Models

### U-Net

The baseline model follows the original U-Net architecture with:

* Encoder-decoder design
* Skip connections
* Transposed convolution upsampling
* Four output segmentation classes

---

### Ret-UNet

Ret-UNet extends U-Net by introducing:

* Retention Blocks in the bottleneck
* Distance-aware self-retention mechanism
* Deep supervision through auxiliary segmentation heads

These additions improve long-range feature modeling while maintaining efficient computation.

---

## Evaluation Metrics

Model performance is evaluated using:

* Dice Coefficient
* HD95 (95th Percentile Hausdorff Distance)

Training uses a combined loss consisting of:

* Cross Entropy Loss
* Soft Dice Loss

---

## Results

| Model    | Best Validation Dice | Final Validation HD95 |
| -------- | -------------------: | --------------------: |
| U-Net    |            **0.930** |               ~3.5 px |
| Ret-UNet |            **0.943** |               ~2.9 px |

Ret-UNet achieves improved segmentation accuracy and lower boundary error while converging faster than the baseline U-Net.

---

## Dependencies

Install the required packages:

```bash
pip install torch torchvision numpy Pillow matplotlib nibabel opencv-python scipy tqdm
```

---

## Notebook

The repository also includes **`acdc_segmentation.ipynb`**, a Google Colab notebook containing:

* Data preprocessing
* Dataset preparation
* Model training
* Evaluation
* Prediction visualization

---

## References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). **U-Net: Convolutional Networks for Biomedical Image Segmentation.**
2. ACDC Challenge: https://www.creatis.insa-lyon.fr/Challenge/acdc/

