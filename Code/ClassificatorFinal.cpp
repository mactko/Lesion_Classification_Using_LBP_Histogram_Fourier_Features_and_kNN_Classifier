#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <complex>
#include <iomanip>
#include <numeric>
#include <map>  

namespace fs = std::filesystem;

// ============================================================================
// CONFIGURATION
// ============================================================================

struct ClassificationConfig
{
    // Data paths
    std::string benignFolder = R"benign_lesion_dataset_folder";
    std::string malignantFolder = R"malignant_lesion_dataset_folder";

    // Cross-validation
    int numSplits = 50;       // Number of train/test splits
    double trainRatio = 0.80; // 80% training, 20% testing

    // LBP-HF parameters
    int lbpNeighbors = 8;                  // Number of sampling points (P in paper)
    int lbpGridX = 1;                      // Spatial grid X divisions
    int lbpGridY = 1;                      // Spatial grid Y divisions
    bool lbpMultiScale = true;             // Use multiple scales
    std::vector<int> lbpRadii = {1, 3, 5}; // Multiple radii for multi-scale
    bool lbpMultiColor = true;  

    enum ColorSpace { 
        RGB,   // Red, Green, Blue (standard)
        HSV,   // Hue, Saturation, Value (perceptual)
        LAB    // Lightness, A (green-red), B (blue-yellow) (perceptually uniform)
    };
    ColorSpace colorSpace = RGB;  // Default to RGB

    // KNN parameters
    std::vector<int> knnKValues = {3, 5, 7, 9, 11, 13, 15, 17, 19, 21}; // Different K values to test

    // Output
    std::string resultsFile = "lbphf_classification_results.csv";
    bool saveFeatures = true;
    std::string featuresFile = "lbphf_extracted_features.csv";
};

// ============================================================================
// DATA STRUCTURES
// ============================================================================

/**
 * Represents a single image with its features and label
 */
struct ImageData
{
    std::string filename;
    std::vector<float> features; // LBP-HF features
    int label;                   // 0 = benign, 1 = malignant

    std::vector<float> getCombinedFeatures() const
    {
        return features;
    }
};

/**
 * Train/test split indices
 */
struct Split
{
    std::vector<int> trainIndices;
    std::vector<int> testIndices;
};

/**
 * Classification results for one split
 */
struct SplitResults
{
    int splitNumber;
    int truePositives;  // Correctly classified malignant
    int trueNegatives;  // Correctly classified benign
    int falsePositives; // Benign classified as malignant
    int falseNegatives; // Malignant classified as benign

    // Computed metrics
    double accuracy;
    double sensitivity; // True positive rate (recall for malignant)
    double specificity; // True negative rate
    double precision;   // Positive predictive value
    double f1Score;

    void computeMetrics()
    {
        int total = truePositives + trueNegatives + falsePositives + falseNegatives;
        accuracy = (double)(truePositives + trueNegatives) / total;

        sensitivity = (truePositives + falseNegatives > 0) ? (double)truePositives / (truePositives + falseNegatives) : 0.0;

        specificity = (trueNegatives + falsePositives > 0) ? (double)trueNegatives / (trueNegatives + falsePositives) : 0.0;

        precision = (truePositives + falsePositives > 0) ? (double)truePositives / (truePositives + falsePositives) : 0.0;

        f1Score = (precision + sensitivity > 0) ? 2.0 * (precision * sensitivity) / (precision + sensitivity) : 0.0;
    }
};

/**
 * 2D LBP histogram structure
 * Organized as h(n, r) where:
 *   n = number of 1-bits in pattern (0 to P)
 *   r = rotation/position of pattern (0 to P-1)
 */
struct LBPHistogram2D
{
    std::vector<std::vector<float>> data; // Shape: (P+1) × P
    int neighbors;                        // Number of neighbors (P)

    LBPHistogram2D(int P) : neighbors(P)
    {
        // Allocate histogram
        // Row 0: all zeros pattern
        // Row 1 to P-1: uniform patterns with 1 to P-1 ones
        // Row P: all ones pattern
        data.resize(P + 1, std::vector<float>(P, 0.0f));
    }
};

// ============================================================================
// LBP HELPER FUNCTIONS
// ============================================================================

/**
 * Check if pattern is uniform (at most 2 bitwise transitions)
 */
bool isUniformPattern(int pattern, int neighbors)
{
    int transitions = 0;
    int lastBit = pattern & 1;

    for (int i = 1; i < neighbors; i++)
    {
        int bit = (pattern >> i) & 1;
        if (bit != lastBit)
            transitions++;
        lastBit = bit;
    }

    // Check wrap-around transition
    if (((pattern >> (neighbors - 1)) & 1) != (pattern & 1))
        transitions++;

    return transitions <= 2;
}

/**
 * Count number of 1-bits in pattern
 */
int countOnes(int pattern, int neighbors)
{
    int count = 0;
    for (int i = 0; i < neighbors; i++)
    {
        if ((pattern >> i) & 1)
            count++;
    }
    return count;
}

/**
 * Find position of first 1-bit (rotation parameter)
 */
int findFirstOne(int pattern, int neighbors)
{
    for (int i = 0; i < neighbors; i++)
    {
        if ((pattern >> i) & 1)
            return i;
    }
    return 0; // All zeros case
}

std::vector<cv::Mat> convertAndSplitColorSpace(const cv::Mat &img, 
                                                ClassificationConfig::ColorSpace colorSpace)
{
    std::vector<cv::Mat> channels;
    
    // Check if image is already grayscale
    if (img.channels() == 1)
    {
        // If grayscale, return single channel (no color information)
        channels.push_back(img.clone());
        return channels;
    }
    
    cv::Mat converted;
    
    switch(colorSpace)
    {
        case ClassificationConfig::ColorSpace::RGB:
        {
            // OpenCV loads as BGR, convert to RGB for consistency
            cv::cvtColor(img, converted, cv::COLOR_BGR2RGB);
            cv::split(converted, channels);
            // channels[0] = R, channels[1] = G, channels[2] = B
            break;
        }
        
        case ClassificationConfig::ColorSpace::HSV:
        {
            // Convert BGR to HSV
            cv::cvtColor(img, converted, cv::COLOR_BGR2HSV);
            cv::split(converted, channels);
            // channels[0] = H (0-179), channels[1] = S (0-255), channels[2] = V (0-255)
            // NOTE: OpenCV H is in [0,179] not [0,255] to fit in uint8
            break;
        }
        
        case ClassificationConfig::ColorSpace::LAB:
        {
            // Convert BGR to LAB
            cv::cvtColor(img, converted, cv::COLOR_BGR2Lab);
            cv::split(converted, channels);
            // channels[0] = L (0-255, lightness)
            // channels[1] = A (0-255, green-red, 128=neutral)
            // channels[2] = B (0-255, blue-yellow, 128=neutral)
            break;
        }
    }
    
    return channels;
}

/**
 * Compute spectral band energy features from Fourier magnitudes
 * 
 * Divides the frequency spectrum into bands and computes energy in each band.
 * This reveals whether texture has:
 * - High low-frequency energy → Smooth, coarse patterns (typical benign)
 * - High high-frequency energy → Irregular, fine-scale chaos (typical melanoma)
 * 
 * For melanoma detection:
 * - Benign: Energy concentrated in low frequencies (regular patterns)
 * - Malignant: Energy spread across frequencies (irregular patterns)
 * 
 * @param fourierMags Fourier magnitude spectrum for each pattern type
 * @return Vector of normalized band energies for each pattern type
 */
std::vector<float> computeSpectralBandEnergy(const std::vector<std::vector<float>>& fourierMags)
{
    std::vector<float> bandFeatures;
    
    // For each pattern type (each row of the Fourier transform)
    for (const auto& row : fourierMags)
    {
        if (row.empty()) continue;
        
        int numFreqs = row.size();
        
        // Compute total energy for normalization
        float totalEnergy = 0;
        for (float mag : row)
        {
            totalEnergy += mag * mag;
        }
        
        if (totalEnergy < 1e-10)
        {
            // If no energy, set all band energies to 0
            // Number of bands = 3 (low, mid, high)
            bandFeatures.push_back(0.0f);  // Low band
            bandFeatures.push_back(0.0f);  // Mid band
            bandFeatures.push_back(0.0f);  // High band
            continue;
        }
        
        // Define frequency bands (divide spectrum into thirds)
        // Low frequencies: 0 to numFreqs/3
        // Mid frequencies: numFreqs/3 to 2*numFreqs/3
        // High frequencies: 2*numFreqs/3 to numFreqs
        
        int lowEnd = numFreqs / 3;
        int midEnd = 2 * numFreqs / 3;
        
        float lowEnergy = 0;
        float midEnergy = 0;
        float highEnergy = 0;
        
        // Compute energy in each band
        for (int u = 0; u < numFreqs; u++)
        {
            float energy = row[u] * row[u];
            
            if (u < lowEnd)
            {
                lowEnergy += energy;
            }
            else if (u < midEnd)
            {
                midEnergy += energy;
            }
            else
            {
                highEnergy += energy;
            }
        }
        
        // Normalize by total energy (creates percentage of energy in each band)
        // This makes features scale-invariant and prevents overpowering other features
        lowEnergy /= totalEnergy;
        midEnergy /= totalEnergy;
        highEnergy /= totalEnergy;
        
        // Add normalized band energies as features
        bandFeatures.push_back(lowEnergy);
        bandFeatures.push_back(midEnergy);
        bandFeatures.push_back(highEnergy);
    }
    
    return bandFeatures;
}

/**
 * Z-score normalization of feature vector
 * Standardizes features to have mean=0 and std=1
 * 
 * Normalized feature: (f_i - mean) / std
 * 
 * This makes features comparable across different scales and ranges,
 * which is particularly important for KNN since it uses distance metrics.
 * 
 * @param allFeatures All feature vectors from the dataset
 * @return Z-score normalized feature vectors
 */
std::vector<std::vector<float>> zScoreNormalizeFeatures(
    const std::vector<std::vector<float>>& allFeatures)
{
    if (allFeatures.empty()) return allFeatures;
    
    int numSamples = allFeatures.size();
    int numFeatures = allFeatures[0].size();
    
    // Compute mean for each feature dimension
    std::vector<float> means(numFeatures, 0.0f);
    for (const auto& features : allFeatures)
    {
        for (int i = 0; i < numFeatures; i++)
        {
            means[i] += features[i];
        }
    }
    for (int i = 0; i < numFeatures; i++)
    {
        means[i] /= numSamples;
    }
    
    // Compute standard deviation for each feature dimension
    std::vector<float> stds(numFeatures, 0.0f);
    for (const auto& features : allFeatures)
    {
        for (int i = 0; i < numFeatures; i++)
        {
            float diff = features[i] - means[i];
            stds[i] += diff * diff;
        }
    }
    for (int i = 0; i < numFeatures; i++)
    {
        stds[i] = std::sqrt(stds[i] / numSamples);
        // Avoid division by zero for constant features
        if (stds[i] < 1e-10) stds[i] = 1.0f;
    }
    
    // Normalize all features
    std::vector<std::vector<float>> normalized = allFeatures;
    for (auto& features : normalized)
    {
        for (int i = 0; i < numFeatures; i++)
        {
            features[i] = (features[i] - means[i]) / stds[i];
        }
    }
    
    return normalized;
}

// ============================================================================
// SPECTRAL FEATURE COMPUTATION
// ============================================================================

/**
 * Compute spectral centroid and spread from Fourier magnitudes
 * 
 * Spectral Centroid: Weighted average of frequencies (center of mass)
 * - Low centroid = Regular, smooth texture (benign)
 * - High centroid = Irregular, chaotic texture (malignant)
 * 
 * Spectral Spread: Standard deviation around centroid
 * - Low spread = Narrow frequency distribution (regular pattern)
 * - High spread = Wide frequency distribution (irregular pattern)
 * 
 * @param fourierMags Fourier magnitude spectrum for each pattern type
 * @return Vector of [centroid_n0, spread_n0, centroid_n1, spread_n1, ...]
 */
std::vector<float> computeSpectralFeatures(const std::vector<std::vector<float>>& fourierMags)
{
    std::vector<float> spectralFeatures;
    
    // For each pattern type (each row of the Fourier transform)
    for (const auto& row : fourierMags)
    {
        if (row.empty()) continue;
        
        // Compute total energy
        float totalEnergy = 0;
        for (float mag : row)
        {
            totalEnergy += mag * mag;  // Energy = magnitude squared
        }
        
        if (totalEnergy < 1e-10)
        {
            // If no energy, set centroid and spread to 0
            spectralFeatures.push_back(0.0f);
            //spectralFeatures.push_back(0.0f);
            continue;
        }
        
        /*
        // Compute spectral centroid (weighted average frequency)
        float centroid = 0;
        for (size_t u = 0; u < row.size(); u++)
        {
            float energy = row[u] * row[u];
            centroid += u * energy;
        }
        centroid /= totalEnergy;
        */

        
        float entropy = 0;
        for (float mag : row)
        {
            float prob = (mag * mag) / totalEnergy;
            if (prob > 1e-10)
            {
                entropy -= prob * std::log2(prob);
            }
        }
        spectralFeatures.push_back(entropy);
        

        // Compute spectral spread (standard deviation around centroid)
        /*
        float spread = 0;
        for (size_t u = 0; u < row.size(); u++)
        {
            float energy = row[u] * row[u];
            float diff = u - centroid;
            spread += diff * diff * energy;
        }
        spread = std::sqrt(spread / totalEnergy);
        */
        // Add centroid and spread as features
        //spectralFeatures.push_back(centroid);
        //spectralFeatures.push_back(spread);
    }

    /*
    // During feature extraction, compare consecutive pattern types
    for (size_t n = 1; n < fourierMags.size(); n++)
    {
        float flux = 0;
        for (size_t u = 0; u < fourierMags[n].size(); u++)
        {
            float diff = fourierMags[n][u] - fourierMags[n - 1][u];
            flux += diff * diff;
        }
        spectralFeatures.push_back(std::sqrt(flux));
    }
    */

    return spectralFeatures;
}


// ============================================================================
// LBP CODE COMPUTATION
// ============================================================================

/**
 * Compute uniform LBP code for a single pixel
 * Returns (n, r) pair where:
 *   n = number of 1-bits (pattern type)
 *   r = rotation (position of first 1-bit)
 * Returns (-1, -1) for non-uniform patterns
 */
std::pair<int, int> computeUniformLBPCode(const cv::Mat &gray, int cx, int cy,
                                          int radius, int neighbors)
{
    float centerValue = gray.at<uchar>(cy, cx);
    int code = 0;

    // Sample points around circle
    for (int n = 0; n < neighbors; n++)
    {
        double angle = 2.0 * CV_PI * n / neighbors;
        double x = cx + radius * cos(angle);
        double y = cy + radius * sin(angle);

        // Bilinear interpolation for sub-pixel accuracy
        int x0 = (int)floor(x), y0 = (int)floor(y);
        int x1 = x0 + 1, y1 = y0 + 1;

        if (x0 < 0 || x1 >= gray.cols || y0 < 0 || y1 >= gray.rows)
            continue;

        double dx = x - x0, dy = y - y0;

        float value = (1 - dx) * (1 - dy) * gray.at<uchar>(y0, x0) +
                      dx * (1 - dy) * gray.at<uchar>(y0, x1) +
                      (1 - dx) * dy * gray.at<uchar>(y1, x0) +
                      dx * dy * gray.at<uchar>(y1, x1);

        if (value >= centerValue)
        {
            code |= (1 << n);
        }
    }

    // Check if uniform
    if (!isUniformPattern(code, neighbors))
    {
        return {-1, -1}; // Non-uniform pattern
    }

    // For uniform patterns, extract (n, r)
    int n = countOnes(code, neighbors); // Number of 1-bits
    int r = 0;

    // Find rotation (position of first 1-bit)
    if (n > 0 && n < neighbors)
    {
        r = findFirstOne(code, neighbors);
    }

    return {n, r};
}

// ============================================================================
// 2D HISTOGRAM EXTRACTION
// ============================================================================

/**
 * Extract 2D LBP histogram from grayscale image region
 *
 * This is the key data structure for LBP-HF:
 * - Rows represent pattern types (number of 1-bits)
 * - Columns represent rotations of that pattern
 *
 * When image rotates by angle α = a*(360°/P), histogram row shifts by a positions
 * This property enables rotation-invariant features via Fourier transform
 */
LBPHistogram2D extractLBPHistogram2D(const cv::Mat &gray, int radius, int neighbors)
{
    LBPHistogram2D hist(neighbors);

    // Compute LBP codes for all valid pixels
    for (int y = radius; y < gray.rows - radius; y++)
    {
        for (int x = radius; x < gray.cols - radius; x++)
        {
            auto [n, r] = computeUniformLBPCode(gray, x, y, radius, neighbors);

            // Increment appropriate bin in 2D histogram
            if (n >= 0 && n <= neighbors && r >= 0 && r < neighbors)
            {
                hist.data[n][r] += 1.0f;
            }
            // Non-uniform patterns are discarded (could add special row)
        }
    }

    // Normalize histogram (L1 normalization)
    float total = 0;
    for (int n = 0; n <= neighbors; n++)
    {
        for (int r = 0; r < neighbors; r++)
        {
            total += hist.data[n][r];
        }
    }

    if (total > 0)
    {
        for (int n = 0; n <= neighbors; n++)
        {
            for (int r = 0; r < neighbors; r++)
            {
                hist.data[n][r] /= total;
            }
        }
    }

    return hist;
}

// ============================================================================
// FOURIER TRANSFORM OF HISTOGRAM (KEY INNOVATION!)
// ============================================================================

/**
 * Compute Discrete Fourier Transform of each row in LBP histogram
 *
 * From paper Eq. 4:
 * H(n, u) = Σ(r=0 to P-1) h(n,r) * exp(-i*2π*u*r/P)
 *
 * Key insight: Image rotation causes cyclic shift in histogram rows.
 * DFT magnitude |H(n, u)| is invariant to cyclic shifts!
 * Therefore |H(n, u)| is rotation-invariant.
 *
 * This is better than LBP^riu2 which loses orientation distribution info.
 *
 * @param hist 2D LBP histogram h(n, r)
 * @return Fourier magnitude spectrum |H(n, u)| for each pattern type
 */
std::vector<std::vector<float>> computeHistogramFourier(const LBPHistogram2D &hist)
{
    int P = hist.neighbors;

    // Result: magnitude spectrum for each row
    std::vector<std::vector<float>> fourierMagnitudes;

    // For each row n (pattern type with n 1-bits)
    for (int n = 0; n <= P; n++)
    {
        std::vector<float> rowMagnitudes;

        // Special cases: all zeros (n=0) and all ones (n=P)
        // These patterns have no rotational variation
        if (n == 0 || n == P)
        {
            // Just take DC component (sum of row)
            float dc = 0;
            for (int r = 0; r < P; r++)
            {
                dc += hist.data[n][r];
            }
            rowMagnitudes.push_back(dc);
            fourierMagnitudes.push_back(rowMagnitudes);
            continue;
        }

        // For uniform patterns (1 ≤ n ≤ P-1), compute DFT
        // We only need half the spectrum due to Hermitian symmetry
        int numFreqs = P / 2 + 1;

        for (int u = 0; u < numFreqs; u++)
        {
            // Compute H(n, u) = Σ h(n,r) * exp(-i*2π*u*r/P)
            std::complex<float> sum(0.0f, 0.0f);

            for (int r = 0; r < P; r++)
            {
                float angle = -2.0f * CV_PI * u * r / P;
                std::complex<float> expTerm(cos(angle), sin(angle));
                sum += hist.data[n][r] * expTerm;
            }

            // Take magnitude: |H(n, u)|
            // This is rotation-invariant! (Eq. 8 in paper)
            float magnitude = std::abs(sum);
            rowMagnitudes.push_back(magnitude);
        }

        fourierMagnitudes.push_back(rowMagnitudes);
    }

    return fourierMagnitudes;
}

// ============================================================================
// COMPLETE LBP-HF FEATURE EXTRACTION
// ============================================================================

/**
 * Extract LBP-HF features from image at single scale
 *
 * Steps:
 * 1. Divide image into spatial grid (gridX × gridY regions)
 * 2. For each region:
 *    a. Extract 2D LBP histogram h(n, r)
 *    b. Apply DFT to each row: H(n, u) = DFT(h(n, *))
 *    c. Extract magnitude spectrum |H(n, u)|
 * 3. Concatenate features from all regions
 *
 * Result: Rotation-invariant texture descriptor that preserves
 * orientation distribution information (unlike LBP^riu2)
 *
 * Feature vector size for P=8, single scale, gridX×gridY regions:
 * - Pattern n=0: 1 feature (DC only)
 * - Patterns n=1 to 7: 5 features each (P/2+1 frequencies)
 * - Pattern n=8: 1 feature (DC only)
 * - Total per region: 1 + 7*5 + 1 = 37 features
 * - Total: 37 × gridX × gridY features
 */
std::vector<float> extractLBPHFFeatures(const cv::Mat &img, int radius, int neighbors,
                                        int gridX, int gridY)
{
    // Convert to grayscale
    cv::Mat gray;
    if (img.channels() == 3)
    {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    }
    else
    {
        gray = img.clone();
    }

    std::vector<float> allFeatures;

    int regionWidth = gray.cols / gridX;
    int regionHeight = gray.rows / gridY;

    // Process each spatial region (spatial pyramid)
    for (int gy = 0; gy < gridY; gy++)
    {
        for (int gx = 0; gx < gridX; gx++)
        {
            // Extract region
            cv::Rect roi(gx * regionWidth, gy * regionHeight,
                         regionWidth, regionHeight);
            cv::Mat region = gray(roi);

            // Step 1: Extract 2D LBP histogram h(n, r) for this region
            LBPHistogram2D hist = extractLBPHistogram2D(region, radius, neighbors);

            // Step 2: Apply Fourier transform to histogram rows
            // This creates rotation-invariant features!
            auto fourierMags = computeHistogramFourier(hist);

            // Step 3: Flatten Fourier magnitudes into feature vector
            // This is the LBP-HF descriptor!
            
            for (const auto &row : fourierMags)
            {
                allFeatures.insert(allFeatures.end(), row.begin(), row.end());
            }
                
            
            // Step 3: Extract rotation-invariant spectral features
            // (a) Spectral centroid and spread (weighted avg and std dev of frequencies)
            //std::vector<float> spectralFeats = computeSpectralFeatures(fourierMags);
            //allFeatures.insert(allFeatures.end(), spectralFeats.begin(), spectralFeats.end());

            // (b) Spectral band energy (energy distribution across frequency bands)
            //std::vector<float> bandEnergyFeats = computeSpectralBandEnergy(fourierMags);
            //allFeatures.insert(allFeatures.end(), bandEnergyFeats.begin(), bandEnergyFeats.end());
        }
    }

    return allFeatures;
}

/**
 * Extract multi-scale LBP-HF features
 *
 * Extracts LBP-HF at multiple radii and concatenates features.
 * This captures texture information at different scales:
 * - R=1: Fine details
 * - R=2: Medium-scale structures
 * - R=3: Coarse patterns
 *
 */
std::vector<float> extractMultiScaleLBPHF(const cv::Mat &img,
                                          const std::vector<int> &radii,
                                          int neighbors, int gridX, int gridY)
{
    std::vector<float> allFeatures;

    for (int radius : radii)
    {
        std::vector<float> features = extractLBPHFFeatures(img, radius, neighbors,
                                                           gridX, gridY);
        allFeatures.insert(allFeatures.end(), features.begin(), features.end());
    }

    return allFeatures;
}

// ============================================================================
// MULTI-COLOR LBP-HF FEATURE EXTRACTION
// ============================================================================

/**
 * Extract LBP-HF features from multiple color channels in specified color space
 * 
 * Instead of converting to grayscale, this extracts LBP-HF from each channel
 * of the specified color space (RGB, HSV, or LAB), then concatenates all features.
 * 
 * This captures color-texture information that grayscale loses.
 * Particularly useful for melanoma where color variation is diagnostic.
 * 
 * @param img Input color image (BGR format)
 * @param radius LBP radius
 * @param neighbors Number of LBP neighbors
 * @param gridX Spatial grid X divisions
 * @param gridY Spatial grid Y divisions
 * @param colorSpace Which color space to use (RGB, HSV, or LAB)
 * @return Concatenated LBP-HF features from all channels in specified color space
 */
std::vector<float> extractMultiColorLBPHF(const cv::Mat &img, int radius, int neighbors,
                                          int gridX, int gridY,
                                          ClassificationConfig::ColorSpace colorSpace)
{
    std::vector<float> allFeatures;
    
    // Check if image is already grayscale
    if (img.channels() == 1)
    {
        // If grayscale, just extract normally
        return extractLBPHFFeatures(img, radius, neighbors, gridX, gridY);
    }
    
    // Convert to target color space and split into channels
    std::vector<cv::Mat> channels = convertAndSplitColorSpace(img, colorSpace);
    
    // Extract LBP-HF from each channel independently
    for (size_t c = 0; c < channels.size(); c++)
    {
        std::vector<float> channelFeatures = extractLBPHFFeatures(
            channels[c], radius, neighbors, gridX, gridY);
        
        // Concatenate features from this channel
        allFeatures.insert(allFeatures.end(), 
                          channelFeatures.begin(), 
                          channelFeatures.end());
    }
    
    return allFeatures;
}

/**
 * Extract multi-scale AND multi-color LBP-HF features in specified color space
 * 
 * Combines both multi-scale and multi-color:
 * - For each scale (radius)
 *   - For each color channel in specified space (RGB/HSV/LAB)
 *     - Extract LBP-HF features
 * 
 * Result: Very high-dimensional feature vector capturing:
 * - Fine to coarse texture (multi-scale)
 * - Color-texture relationships (multi-color)
 * - Perceptual color information (HSV/LAB advantages)
 * 
 * Feature size for P=8, 3 scales, 3 channels, 1×1 grid:
 * 45 features/region × 1 region × 3 scales × 3 channels = 405 features
 */
std::vector<float> extractMultiScaleMultiColorLBPHF(const cv::Mat &img,
                                                     const std::vector<int> &radii,
                                                     int neighbors, int gridX, int gridY,
                                                     ClassificationConfig::ColorSpace colorSpace)
{
    std::vector<float> allFeatures;
    
    // For each scale
    for (int radius : radii)
    {
        // Extract multi-color features at this scale in specified color space
        std::vector<float> scaleFeatures = extractMultiColorLBPHF(
            img, radius, neighbors, gridX, gridY, colorSpace);
        
        allFeatures.insert(allFeatures.end(), 
                          scaleFeatures.begin(), 
                          scaleFeatures.end());
    }
    
    return allFeatures;
}


// ============================================================================
// FEATURE NORMALIZATION
// ============================================================================

/**
 * L2 normalization of feature vector
 * Makes features scale-invariant and improves KNN performance
 * 
 * Normalized feature: f_i / ||f||_2
 * where ||f||_2 = sqrt(sum of f_i^2)
 * 
 * @param features Input feature vector
 * @return L2-normalized feature vector
 */
std::vector<float> l2NormalizeFeatures(const std::vector<float>& features)
{
    // Compute L2 norm
    float norm = 0;
    for (float f : features)
    {
        norm += f * f;
    }
    norm = std::sqrt(norm);
    
    // Normalize
    std::vector<float> normalized = features;
    if (norm > 1e-10)  // Avoid division by zero
    {
        for (float& f : normalized)
        {
            f /= norm;
        }
    }
    
    return normalized;
}


// ============================================================================
// DATA LOADING
// ============================================================================

/**
 * Load all images from folder and extract LBP-HF features
 */
std::vector<ImageData> loadImagesFromFolder(const std::string &folder,
                                            int label,
                                            const ClassificationConfig &config)
{
    std::vector<ImageData> dataset;

    std::cout << "Loading images from: " << folder << std::endl;
    std::cout << "Label: " << (label == 0 ? "Benign" : "Malignant") << std::endl;

    int count = 0;
    for (const auto &entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file())
            continue;

        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp")
            continue;

        cv::Mat img = cv::imread(entry.path().string());
        if (img.empty())
        {
            std::cerr << "Failed to load: " << entry.path().filename() << std::endl;
            continue;
        }

        ImageData data;
        data.filename = entry.path().filename().string();
        data.label = label;

        // Extract LBP-HF features (rotation-invariant texture descriptor)
        if (config.lbpMultiColor && img.channels() == 3)
        {
            // Multi-color extraction in specified color space
            if (config.lbpMultiScale)
            {
                // Multi-scale + Multi-color
                data.features = extractMultiScaleMultiColorLBPHF(
                    img, config.lbpRadii, config.lbpNeighbors,
                    config.lbpGridX, config.lbpGridY, config.colorSpace);
            }
            else
            {
                // Single-scale + Multi-color
                data.features = extractMultiColorLBPHF(
                    img, config.lbpRadii[0], config.lbpNeighbors,
                    config.lbpGridX, config.lbpGridY, config.colorSpace);
            }
        }
        else
        {
            // Grayscale extraction (original behavior)
            if (config.lbpMultiScale)
            {
                data.features = extractMultiScaleLBPHF(
                    img, config.lbpRadii, config.lbpNeighbors,
                    config.lbpGridX, config.lbpGridY);
            }
            else
            {
                data.features = extractLBPHFFeatures(
                    img, config.lbpRadii[0], config.lbpNeighbors,
                    config.lbpGridX, config.lbpGridY);
            }
        }
        //data.features = l2NormalizeFeatures(data.features);
        dataset.push_back(data);
        count++;

        if (count % 50 == 0)
        {
            std::cout << "  Processed " << count << " images..." << std::endl;
        }
    }

    std::cout << "  Total loaded: " << count << " images" << std::endl;

    if (count > 0)
    {
        int featureSize = dataset[0].features.size();

        // Calculate expected feature size for verification
        int P = config.lbpNeighbors;
        int regions = config.lbpGridX * config.lbpGridY;
        int scales = config.lbpMultiScale ? config.lbpRadii.size() : 1;
        int channels = config.lbpMultiColor ? 3 : 1;  // Assume 3 if multi-color enabled

        // Features per region per scale per channel:
        // n=0: 1 feature, n=1 to P-1: (P/2+1) features each, n=P: 1 feature
        int featuresPerRegion = P + 1;
        int expectedSize = featuresPerRegion * regions * scales * channels;

        std::cout << "  LBP-HF feature size: " << featureSize;
        if (config.lbpMultiScale)
            std::cout << " (multi-scale)";
        if (config.lbpMultiColor)  // FIXED: removed && img.channels() == 3
            std::cout << " (multi-color)";
        std::cout << std::endl;
        std::cout << "    Expected: " << expectedSize << " = " << featuresPerRegion
                  << " features/region × " << regions << " regions × " << scales 
                  << " scales × " << channels << " channels"
                  << std::endl;

        if (featureSize != expectedSize)
        {
            std::cout << "    WARNING: Feature size mismatch!" << std::endl;
        }
    }
    std::cout << std::endl;

    return dataset;
}

// ============================================================================
// TRAIN/TEST SPLITTING
// ============================================================================

/**
 * Create stratified random splits for cross-validation
 */
std::vector<Split> createStratifiedSplits(int benignCount, int malignantCount,
                                          int numSplits, double trainRatio,
                                          unsigned int seed = 42)
{
    std::mt19937 rng(seed);
    std::vector<Split> splits;

    int benignTrain = (int)(benignCount * trainRatio);
    int malignantTrain = (int)(malignantCount * trainRatio);

    std::cout << "Creating " << numSplits << " stratified splits:" << std::endl;
    std::cout << "  Benign: " << benignTrain << " train, "
              << (benignCount - benignTrain) << " test" << std::endl;
    std::cout << "  Malignant: " << malignantTrain << " train, "
              << (malignantCount - malignantTrain) << " test" << std::endl;
    std::cout << std::endl;

    for (int split = 0; split < numSplits; split++)
    {
        Split s;

        // Create and shuffle benign indices
        std::vector<int> benignIndices(benignCount);
        std::iota(benignIndices.begin(), benignIndices.end(), 0);
        std::shuffle(benignIndices.begin(), benignIndices.end(), rng);

        // Create and shuffle malignant indices
        std::vector<int> malignantIndices(malignantCount);
        std::iota(malignantIndices.begin(), malignantIndices.end(), benignCount);
        std::shuffle(malignantIndices.begin(), malignantIndices.end(), rng);

        // Split benign
        s.trainIndices.insert(s.trainIndices.end(),
                              benignIndices.begin(),
                              benignIndices.begin() + benignTrain);
        s.testIndices.insert(s.testIndices.end(),
                             benignIndices.begin() + benignTrain,
                             benignIndices.end());

        // Split malignant
        s.trainIndices.insert(s.trainIndices.end(),
                              malignantIndices.begin(),
                              malignantIndices.begin() + malignantTrain);
        s.testIndices.insert(s.testIndices.end(),
                             malignantIndices.begin() + malignantTrain,
                             malignantIndices.end());

        // Shuffle combined sets
        std::shuffle(s.trainIndices.begin(), s.trainIndices.end(), rng);
        std::shuffle(s.testIndices.begin(), s.testIndices.end(), rng);

        splits.push_back(s);
    }

    return splits;
}

// ============================================================================
// KNN CLASSIFICATION
// ============================================================================

/**
 * Train and evaluate KNN classifier on one split
 */
SplitResults evaluateSplit(const std::vector<ImageData> &dataset,
                           const Split &split,
                           int k)
{
    // Prepare training data
    cv::Mat trainFeatures, trainLabels;

    for (int idx : split.trainIndices)
    {
        std::vector<float> features = dataset[idx].getCombinedFeatures();
        cv::Mat row(1, features.size(), CV_32F, features.data());
        trainFeatures.push_back(row.clone());
        trainLabels.push_back(dataset[idx].label);
    }

    // Train KNN classifier
    cv::Ptr<cv::ml::KNearest> knn = cv::ml::KNearest::create();
    knn->setDefaultK(k);
    knn->setIsClassifier(true);
    knn->setAlgorithmType(cv::ml::KNearest::BRUTE_FORCE);

    trainLabels.convertTo(trainLabels, CV_32S);
    knn->train(trainFeatures, cv::ml::ROW_SAMPLE, trainLabels);

    // Evaluate on test set
    SplitResults results = {0};

    for (int idx : split.testIndices)
    {
        std::vector<float> features = dataset[idx].getCombinedFeatures();
        cv::Mat testSample(1, features.size(), CV_32F, features.data());

        float predicted = knn->predict(testSample);
        int predictedLabel = (int)predicted;
        int trueLabel = dataset[idx].label;

        // Update confusion matrix
        if (trueLabel == 1 && predictedLabel == 1)
            results.truePositives++;
        else if (trueLabel == 0 && predictedLabel == 0)
            results.trueNegatives++;
        else if (trueLabel == 0 && predictedLabel == 1)
            results.falsePositives++;
        else if (trueLabel == 1 && predictedLabel == 0)
            results.falseNegatives++;
    }

    results.computeMetrics();
    return results;
}

// ============================================================================
// MAIN CLASSIFICATION PIPELINE
// ============================================================================

int main(int argc, char **argv)
{
    std::cout << "======================================================" << std::endl;
    std::cout << "  Skin Lesion Classification using LBP-HF + KNN" << std::endl;
    std::cout << "  LBP Histogram Fourier Features (Ahonen et al. 2009)" << std::endl;
    std::cout << "======================================================" << std::endl;
    std::cout << std::endl;

    ClassificationConfig config;

    config.lbpMultiColor = true;
    config.colorSpace = ClassificationConfig::ColorSpace::RGB;  // LAB for perceptual uniformity
    config.lbpMultiScale = true;
    config.lbpRadii = {1, 2, 3};

    // Display configuration
    std::cout << "Configuration:" << std::endl;
    std::cout << "  LBP neighbors (P): " << config.lbpNeighbors << std::endl;
    std::cout << "  Spatial grid: " << config.lbpGridX << "×" << config.lbpGridY << std::endl;
    std::cout << "  Multi-scale: " << (config.lbpMultiScale ? "ENABLED" : "DISABLED") << std::endl;
    if (config.lbpMultiScale)
    {
        std::cout << "    Radii: ";
        for (size_t i = 0; i < config.lbpRadii.size(); i++)
        {
            std::cout << config.lbpRadii[i];
            if (i < config.lbpRadii.size() - 1)
                std::cout << ", ";
        }
        std::cout << std::endl;
    }
    std::cout << "  Multi-color: " << (config.lbpMultiColor ? "ENABLED" : "DISABLED");
    if (config.lbpMultiColor)
    {
        std::cout << " (";
        switch (config.colorSpace)
        {
        case ClassificationConfig::ColorSpace::RGB:
            std::cout << "RGB";
            break;
        case ClassificationConfig::ColorSpace::HSV:
            std::cout << "HSV";
            break;
        case ClassificationConfig::ColorSpace::LAB:
            std::cout << "LAB";
            break;
        }
        std::cout << ")";
    }
    std::cout << std::endl;
    std::cout << "  KNN K values: ";
    for (size_t i = 0; i < config.knnKValues.size(); i++)
    {
        std::cout << config.knnKValues[i];
        if (i < config.knnKValues.size() - 1)
            std::cout << ", ";
    }
    std::cout << std::endl;
    std::cout << "  Cross-validation splits: " << config.numSplits << std::endl;
    std::cout << "  Train/test ratio: " << (config.trainRatio * 100) << "% / "
              << ((1 - config.trainRatio) * 100) << "%" << std::endl;
    std::cout << std::endl;

    // ========================================================================
    // STEP 1: LOAD DATA AND EXTRACT LBP-HF FEATURES
    // ========================================================================

    std::cout << "=== STEP 1: Loading images and extracting LBP-HF features ===" << std::endl;
    std::cout << std::endl;

    std::vector<ImageData> benignData = loadImagesFromFolder(
        config.benignFolder, 0, config);

    std::vector<ImageData> malignantData = loadImagesFromFolder(
        config.malignantFolder, 1, config);

    // Combine datasets
    std::vector<ImageData> fullDataset;
    fullDataset.insert(fullDataset.end(), benignData.begin(), benignData.end());
    fullDataset.insert(fullDataset.end(), malignantData.begin(), malignantData.end());
    
    // Apply Z-score normalization across entire dataset
    std::cout << "Applying Z-score normalization..." << std::endl;
    std::vector<std::vector<float>> allFeatures;
    for (const auto& data : fullDataset)
    {
        allFeatures.push_back(data.features);
    }
    
    std::vector<std::vector<float>> normalizedFeatures = zScoreNormalizeFeatures(allFeatures);
    
    for (size_t i = 0; i < fullDataset.size(); i++)
    {
        fullDataset[i].features = normalizedFeatures[i];
    }
    std::cout << "Z-score normalization complete." << std::endl;
    std::cout << std::endl;

    std::cout << "Total dataset size: " << fullDataset.size() << " images" << std::endl;
    std::cout << "  Benign: " << benignData.size() << std::endl;
    std::cout << "  Malignant: " << malignantData.size() << std::endl;
    std::cout << "  LBP-HF feature vector size: "
              << fullDataset[0].getCombinedFeatures().size() << " dimensions" << std::endl;
    std::cout << std::endl;

    // Optional: Save features to CSV
    if (config.saveFeatures)
    {
        std::ofstream file(config.featuresFile);
        file << "Filename,Label";
        for (size_t i = 0; i < fullDataset[0].getCombinedFeatures().size(); i++)
        {
            file << ",Feature" << i;
        }
        file << std::endl;

        for (const auto &data : fullDataset)
        {
            file << data.filename << "," << data.label;
            for (float val : data.getCombinedFeatures())
            {
                file << "," << val;
            }
            file << std::endl;
        }
        file.close();
        std::cout << "Features saved to: " << config.featuresFile << std::endl;
        std::cout << std::endl;
    }

    // ========================================================================
    // STEP 2: CREATE STRATIFIED SPLITS
    // ========================================================================

    std::cout << "=== STEP 2: Creating stratified train/";

    std::vector<Split>
        splits = createStratifiedSplits(
            benignData.size(), malignantData.size(),
            config.numSplits, config.trainRatio);

    // ========================================================================
    // STEP 3: TRAIN AND EVALUATE KNN ON EACH SPLIT FOR EACH K VALUE
    // ========================================================================

    std::cout << "=== STEP 3: Training and evaluating KNN classifier ===" << std::endl;
    std::cout << std::endl;

    // Store results for each K value
    std::map<int, std::vector<SplitResults>> resultsPerK;

    for (int k : config.knnKValues)
    {
        std::cout << "Testing K = " << k << ":" << std::endl;
        std::vector<SplitResults> kResults;

        for (int i = 0; i < config.numSplits; i++)
        {
            std::cout << "  Split " << (i + 1) << "/" << config.numSplits << "..." << std::flush;

            SplitResults results = evaluateSplit(fullDataset, splits[i], k);
            results.splitNumber = i + 1;
            kResults.push_back(results);

            std::cout << " Accuracy: " << std::fixed << std::setprecision(2)
                      << (results.accuracy * 100.0) << "%" << std::endl;
        }

        resultsPerK[k] = kResults;
        std::cout << std::endl;
    }

    std::cout << std::endl;

    // ========================================================================
    // STEP 4: COMPUTE STATISTICS AND SAVE RESULTS FOR EACH K
    // ========================================================================

    std::cout << "=== STEP 4: Computing statistics for each K ===" << std::endl;
    std::cout << std::endl;

    // Save detailed results to CSV
    std::ofstream resultsFile(config.resultsFile);
    resultsFile << "K,Split,TP,TN,FP,FN,Accuracy,Sensitivity,Specificity,Precision,F1Score" << std::endl;

    std::cout << "RESULTS SUMMARY (" << config.numSplits << " splits per K):" << std::endl;
    std::cout << "======================================================" << std::endl;

    for (int k : config.knnKValues)
    {
        auto &allResults = resultsPerK[k];

        // Compute mean metrics
        double meanAcc = 0, meanSens = 0, meanSpec = 0, meanPrec = 0, meanF1 = 0;
        for (const auto &r : allResults)
        {
            meanAcc += r.accuracy;
            meanSens += r.sensitivity;
            meanSpec += r.specificity;
            meanPrec += r.precision;
            meanF1 += r.f1Score;
        }
        meanAcc /= config.numSplits;
        meanSens /= config.numSplits;
        meanSpec /= config.numSplits;
        meanPrec /= config.numSplits;
        meanF1 /= config.numSplits;

        // Compute standard deviations
        double stdAcc = 0, stdSens = 0, stdSpec = 0, stdPrec = 0, stdF1 = 0;
        for (const auto &r : allResults)
        {
            stdAcc += (r.accuracy - meanAcc) * (r.accuracy - meanAcc);
            stdSens += (r.sensitivity - meanSens) * (r.sensitivity - meanSens);
            stdSpec += (r.specificity - meanSpec) * (r.specificity - meanSpec);
            stdPrec += (r.precision - meanPrec) * (r.precision - meanPrec);
            stdF1 += (r.f1Score - meanF1) * (r.f1Score - meanF1);
        }
        stdAcc = sqrt(stdAcc / config.numSplits);
        stdSens = sqrt(stdSens / config.numSplits);
        stdSpec = sqrt(stdSpec / config.numSplits);
        stdPrec = sqrt(stdPrec / config.numSplits);
        stdF1 = sqrt(stdF1 / config.numSplits);

        // Print results for this K
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "\nK = " << k << ":" << std::endl;
        std::cout << "  Accuracy:    " << (meanAcc * 100) << "% ± " << (stdAcc * 100) << "%" << std::endl;
        std::cout << "  Sensitivity: " << (meanSens * 100) << "% ± " << (stdSens * 100) << "%" << std::endl;
        std::cout << "  Specificity: " << (meanSpec * 100) << "% ± " << (stdSpec * 100) << "%" << std::endl;
        std::cout << "  Precision:   " << (meanPrec * 100) << "% ± " << (stdPrec * 100) << "%" << std::endl;
        std::cout << "  F1-Score:    " << (meanF1 * 100) << "% ± " << (stdF1 * 100) << "%" << std::endl;

        // Write individual split results to CSV
        for (const auto &r : allResults)
        {
            resultsFile << k << ","
                        << r.splitNumber << ","
                        << r.truePositives << ","
                        << r.trueNegatives << ","
                        << r.falsePositives << ","
                        << r.falseNegatives << ","
                        << r.accuracy << ","
                        << r.sensitivity << ","
                        << r.specificity << ","
                        << r.precision << ","
                        << r.f1Score << std::endl;
        }

        // Add summary statistics for this K
        resultsFile << k << ",MEAN," << "," << "," << "," << ","
                    << meanAcc << "," << meanSens << "," << meanSpec << ","
                    << meanPrec << "," << meanF1 << std::endl;
        resultsFile << k << ",STD," << "," << "," << "," << ","
                    << stdAcc << "," << stdSens << "," << stdSpec << ","
                    << stdPrec << "," << stdF1 << std::endl;
    }

    std::cout << "======================================================" << std::endl;
    std::cout << std::endl;

    resultsFile.close();
    std::cout << "Detailed results saved to: " << config.resultsFile << std::endl;
    std::cout << std::endl;

    std::cout << "======================================================" << std::endl;
    std::cout << "  Classification complete!" << std::endl;
    std::cout << "======================================================" << std::endl;

    return 0;
}