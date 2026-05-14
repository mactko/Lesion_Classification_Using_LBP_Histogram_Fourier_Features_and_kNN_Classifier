# Skin Lesion Classification System 🧬

A complete computer-aided diagnosis pipeline for automated classification of dermatoscopic skin lesion images using texture-based feature extraction and K-Nearest Neighbors classification.

---

## 🧪 Pipeline

```
Raw Image → Hair Removal → Segmentation → Normalization → Feature Extraction → Classification
```

---

## 🔧 Components

### 1. Hair Removal — `hairRemovalFinal.cpp`

Hybrid approach combining two complementary methods:

- **Blackhat Transform** — detects fine dark structures (dark hairs, ruler markings)
- **E-shaver Algorithm** — computes predominant hair orientation via Radon transform, then applies directional Prewitt filters (3×3 and 3×5 kernels) to separate dark/light hairs by edge polarity

Images are downsampled to 1500px for efficiency. Detected hair regions are reconstructed via **Telea inpainting**. OpenMP parallelization is used for multi-core processing.

---

### 2. Segmentation — `SegmenterFinal.cpp`

- Otsu thresholding on the grayscale image followed by morphological filtering
- Selects the most central, appropriately-sized connected component as the lesion
- Crops to bounding box with a 15% margin for surrounding skin context

---

### 3. Normalization — `ImageNormalization.cpp`

- Resizes to **256×256** pixels and removes gray/black borders automatically
- CLAHE and per-channel color normalization are available but disabled by default — LBP features are inherently illumination-invariant, so aggressive normalization is unnecessary for professionally captured dermatoscopic images

---

### 4. Feature Extraction & Classification — `ClassificatorFinal.cpp`

#### LBP-HF Features

DFT is applied to rows of the 2D LBP histogram and the magnitude spectrum is used as the feature vector, yielding rotation invariance. Features are extracted at **3 scales** across all **3 RGB channels**, producing a **333-dimensional** feature vector per image.

#### Classification

**K-Nearest Neighbors** with Euclidean distance (brute-force, L2 norm), evaluated across **50 stratified random splits** (80/20 train/test, class-balanced). Metrics reported: Accuracy, Sensitivity, Specificity, Precision, F1-Score.

---

## ▶️ Usage

```bash
# 1. Hair removal
./hairRemoval ./raw_images

# 2. Segmentation
./segmenter ./hair_removed_images

# 3. Normalization
./normalizer

# 4. Classification
./classifier
```

Edit the config struct in `ClassificatorFinal.cpp` to set paths and parameters:

```cpp
ClassificationConfig config;

config.benignFolder    = "path/to/benign/normalized";
config.malignantFolder = "path/to/malignant/normalized";

config.lbpMultiScale   = true;
config.lbpRadii        = {1, 2, 3};
config.lbpColorBased   = false;
config.fourierFeatures = 5;

config.knnK            = 7;
config.numSplits       = 50;
config.trainRatio      = 0.80;
```

---

## 📤 Output

The classifier produces:

- **`classification_results.csv`** — per-split confusion matrices and metrics
- **`extracted_features.csv`** — feature vectors for all images (optional)
- **Console summary** — mean ± std deviation across all splits

```
RESULTS SUMMARY (50 splits):
======================================================
Accuracy:    68.75% ± 2.20%
Sensitivity: 79.30% ± 3.50%
Specificity: 59.60% ± 4.20%
Precision:   66.20% ± 2.10%
F1-Score:    71.20% ± 2.50%
======================================================
```

*Submitted as a seminar project for the Pattern Recognition course at the Czech Technical University in Prague.*