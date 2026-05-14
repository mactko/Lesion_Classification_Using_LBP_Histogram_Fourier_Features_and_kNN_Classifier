# Skin Lesion Classification System

A complete computer-aided diagnosis pipeline for automated classification of dermatoscopic skin lesion images using texture-based feature extraction and K-Nearest Neighbors classification.

## Overview

This system implements a full melanoma detection pipeline that processes raw dermatoscopic images through preprocessing, segmentation, normalization, feature extraction, and classification stages. It uses Local Binary Pattern Histogram Fourier (LBP-HF) features - a rotation-invariant texture descriptor that applies Discrete Fourier Transform to LBP histogram rows to achieve superior rotation invariance compared to traditional LBP methods.

## Pipeline Architecture
```
Raw Image → Hair Removal → Segmentation → Normalization → Feature Extraction → Classification
```

## Project Structure
```
├── hairRemovalFinal.cpp          # Hybrid hair removal (E-shaver + Blackhat)
├── SegmenterFinal.cpp            # Lesion segmentation and bounding box extraction
├── ImageNormalization.cpp        # Spatial normalization and contrast enhancement
├── ClassificatorFinal.cpp        # Feature extraction and KNN classification
├── testSegmentedImages.cpp       # Batch processing utilities
├── CMakeLists.txt                # Build configuration
└── UsedImages.txt                # Dataset image list
```

## Components

### 1. Hair Removal (`hairRemovalFinal.cpp`)

Implements a hybrid approach combining two complementary methods:

- **Blackhat Transform**: Detects fine dark structures (dark hairs, ruler markings)
- **E-shaver Algorithm**: 
  - Computes predominant hair orientation using Radon transform
  - Applies directional Prewitt filters (3×3 and 3×5 kernels)
  - Separates dark/light hairs based on edge polarity
  - Robust to both dark and light hair artifacts

**Key Features:**
- Automatic resolution scaling for different image sizes
- Downsampling to 1500px for computational efficiency
- OpenMP parallelization for multi-core processing
- TELEA inpainting for hair region reconstruction

### 2. Segmentation (`SegmenterFinal.cpp`)

Multi-channel adaptive segmentation pipeline:

- Otsu thresholding on the grayscale image
- Morphological filtering (erosion/dilation)
- Selects most central, appropriately-sized component
- Crops to lesion bounding box with 15% margin

**Output**: Tightly cropped lesion images with surrounding skin context

### 3. Normalization (`ImageNormalization.cpp`)

Spatial and intensity standardization:

- **Spatial**: Resize to 256×256 pixels
- **Crop to content**: Removes gray/black borders automatically
- **Optional CLAHE**: Contrast enhancement (disabled by default)
- **Optional color normalization**: Per-channel standardization (disabled by default)

**Rationale**: Minimal normalization preserves texture information. LBP features are inherently illumination-invariant, so aggressive normalization is unnecessary for professionally captured dermatoscopic images.

### 4. Feature Extraction & Classification (`ClassificatorFinal.cpp`)

#### Features

**LBP-HF (Local Binary Pattern Histogram Fourier) - Rotation-Invariant Texture:**
- Constructs 2D histogram h(n,r) where n = number of 1-bits, r = rotation position
- Applies DFT to each histogram row: H(n,u) = DFT(h(n,*))
- Extracts magnitude spectrum |H(n,u)| as features
- Magnitude is invariant to cyclic shifts → rotation-invariant descriptor
- Preserves orientation distribution information (unlike LBP^riu2)

**Feature Dimensions:**
- Baseline (P=8, single scale, 1×1 grid): 37 features
  - Pattern n=0: 1 DC component
  - Patterns n=1 to 7: 5 frequencies each (P/2+1)
  - Pattern n=8: 1 DC component
- Multi-scale (3 radii): 37 × 3 = 111 features
- Multi-color (RGB, 3 channels): 111 × 3 = 333 features

#### Classification

**K-Nearest Neighbors (KNN):**
- K=7 (odd number avoids ties)
- Euclidean distance metric (L2 norm)
- Brute-force search (exhaustive, most accurate)

**Cross-Validation:**
- 50 stratified random splits
- 80/20 train/test ratio
- Balanced benign/malignant sampling per split
- Statistical validation with mean ± std deviation

**Evaluation Metrics:**
- Accuracy, Sensitivity (Recall), Specificity
- Precision, F1-Score

## Dependencies

- **OpenCV 4.x**: Image processing and machine learning
- **C++17**: Filesystem, modern STL features
- **OpenMP**: Multi-threading support (optional but recommended)

## Compilation

### Linux/Mac:
```bash
g++ -o hairRemoval hairRemovalFinal.cpp -std=c++17 `pkg-config --cflags --libs opencv4` -fopenmp -O3
g++ -o segmenter SegmenterFinal.cpp -std=c++17 `pkg-config --cflags --libs opencv4` -O3
g++ -o normalizer ImageNormalization.cpp -std=c++17 `pkg-config --cflags --libs opencv4`
g++ -o classifier ClassificatorFinal.cpp -std=c++17 `pkg-config --cflags --libs opencv4` -O3
```

### Windows (MSVC):
```bash
cl hairRemovalFinal.cpp /std:c++17 /I"C:\opencv\include" /openmp /O2 /link /LIBPATH:"C:\opencv\lib" opencv_world480.lib
cl SegmenterFinal.cpp /std:c++17 /I"C:\opencv\include" /O2 /link /LIBPATH:"C:\opencv\lib" opencv_world480.lib
cl ImageNormalization.cpp /std:c++17 /I"C:\opencv\include" /link /LIBPATH:"C:\opencv\lib" opencv_world480.lib
cl ClassificatorFinal.cpp /std:c++17 /I"C:\opencv\include" /O2 /link /LIBPATH:"C:\opencv\lib" opencv_world480.lib
```

## Usage

### Full Pipeline Example:
```bash
# 1. Hair removal
./hairRemoval ./raw_images

# 2. Segmentation and cropping
./segmenter ./hair_removed_images

# 3. Normalization
./normalizer  # Configure paths in ImageNormalization.cpp

# 4. Classification
./classifier  # Configure paths in ClassificatorFinal.cpp
```

### Configuration

Edit the configuration struct in `ClassificatorFinal.cpp`:
```cpp
ClassificationConfig config;

// Paths
config.benignFolder = "path/to/benign/normalized";
config.malignantFolder = "path/to/malignant/normalized";

// Feature extraction
config.lbpMultiScale = true;        // Enable multi-scale LBP
config.lbpRadii = {1, 2, 3};       // Scales to extract
config.lbpColorBased = false;       // RGB channel extraction
config.fourierFeatures = 5;         // Frequency bins

// Classification
config.knnK = 7;                    // Number of neighbors
config.numSplits = 50;              // Cross-validation splits
config.trainRatio = 0.80;           // Train/test ratio
```

## Dataset

Designed for the **ISIC 2020 Training Dataset** but compatible with any dermatoscopic image collection:
- Input: High-resolution dermatoscopic images (typically 4000×6000 pixels)
- Supported formats: JPG, PNG, BMP
- Expected structure: Separate folders for benign and malignant cases

## Output

The classifier generates:

1. **classification_results.csv**: Per-split confusion matrices and metrics
2. **extracted_features.csv**: Feature vectors for all images (optional)
3. **Console output**: Real-time progress and statistical summary

Example output:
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

## Performance

- **Preprocessing**: ~2-5 seconds per 6000×4000 image (with OpenMP)
- **Feature extraction**: ~0.5-1 second per 256×256 image
- **Classification**: ~0.1 seconds per test sample (KNN inference)

**Expected Accuracy**: 65-75% (literature baseline for LBP-based methods)

## References

- Ahonen et al. "Rotation Invariant Image Description with Local Binary Pattern Histogram Fourier Features" 
- other articles cited in the presented final report

## Author

Developed as part of a Pattern Recognition course project at CVUT (Czech Technical University in Prague).

---

**Note**: This is a research prototype for educational purposes. Not intended for clinical diagnosis without proper medical validation and regulatory approval.