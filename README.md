# LBP Histogram Fourier Features for Skin Lesion Classification 🔬🩺

A C++ implementation of an automated skin lesion classification pipeline using **Local Binary Pattern (LBP) Histogram Fourier (LBP-HF)** features.

> 📄 Full technical report: [`MarjanacMatko_PatternRecognitionReport.pdf`](./MarjanacMatko_PatternRecognitionReport.pdf)

---

## 🗂️ Repository Structure

```
/
├── MarjanacMatko_PatternRecognitionReport.pdf
└── Code/
    ├── ClassificatorFinal.cpp      # Main classification pipeline
    ├── SegmenterFinal.cpp          # Lesion segmentation
    ├── ImageNormalization.cpp      # CLAHE normalization
    ├── hairRemovalFinal.cpp        # Hair detection and inpainting
    ├── hairRemovalFinal.h
    └── testSegmentedImages.cpp     # Segmentation testing utility
```

---

## ⚙️ Dependencies

- **C++17**, **CMake 3.10+**
- **OpenCV 4.x** — image processing
- **OpenMP** — parallelization

---

## 🧪 Pipeline

The pipeline prepares raw dermoscopic images for feature extraction through a series of preprocessing steps. Each stage is critical — in particular, hair removal and segmentation quality directly impact classifier performance, as LBP features are sensitive to local pixel-level noise and boundary artifacts.

| Step | Description |
|------|-------------|
| 🧹 **Hair Removal** | Black-hat morphology + Radon transform + Telea inpainting |
| ✂️ **Segmentation** | OTSU thresholding, largest central region selected |
| 📐 **Normalization** | Resize to 256×256, CLAHE contrast enhancement |
| 📊 **Feature Extraction** | Multi-scale LBP-HF on RGB channels (`R = {1, 3, 5}`) |
| 🤖 **Classification** | k-NN classifier, 80/20 split, averaged over 50 runs |

---

## 📈 Results

A **k-NN classifier** was evaluated across k = {3, 5, 7, 9, 11, 13, 15} using an 80/20 train-test split, repeated over 50 runs. Low k values caused oversensitivity to noise, while high values over-smoothed decision boundaries — optimal performance was reached at **k=13**.

Best configuration: **magnitude spectrum · RGB · radii {1,3,5} · k=13**

| Features | Radii | Color | Acc (%) | F1 (%) |
|----------|-------|-------|---------|--------|
| Mag. spectrum | {1} | Gray | 59.15 | 62.64 |
| Mag. spectrum | {1, 3, 5} | Gray | 64.35 | 66.93 |
| Mag. spectrum | {1, 3, 5} | LAB | 66.05 | 68.39 |
| **Mag. spectrum** | **{1, 3, 5}** | **RGB** | **67.27** | **70.42** |
| Centroid + spread | {1, 3, 5} | RGB | 59.77 | 62.84 |
| Energy bands | {1, 3, 5} | RGB | 58.69 | 61.92 |
| Entropy | {1, 3, 5} | RGB | 58.20 | 60.75 |

---

## 🗃️ Dataset

**[SIIM-ISIC 2020 Challenge Dataset](https://challenge.isic-archive.com/data/#2020)** — 33,126 dermoscopic images, heavily imbalanced (~500 malignant). A balanced subset of **1,000 images** (500 malignant, 500 benign) with manually verified segmentation was used for all experiments.

---

## 👤 Author

**Matko Marjanac**

*Submitted as a seminar project for the Pattern Recognition course at the Czech Technical University in Prague.*