// imageNormalization.h
#ifndef IMAGE_NORMALIZATION_H
#define IMAGE_NORMALIZATION_H

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

/**
 * Parameters for image normalization
 */
struct NormalizationParams {
    int targetSize = 256;           // Target size for resizing (creates targetSize x targetSize image)
    bool maintainAspectRatio = true; // If true, pad image; if false, stretch to fit
    bool applyCLAHE = true;         // Apply Contrast Limited Adaptive Histogram Equalization
    double claheClipLimit = 2.0;    // CLAHE clip limit
    cv::Size claheTileSize = cv::Size(8, 8); // CLAHE tile grid size
    bool normalizeColor = true;     // Normalize color channels (mean and std)
    cv::Scalar targetMean = cv::Scalar(128, 128, 128);  // Target mean for each channel
    cv::Scalar targetStd = cv::Scalar(50, 50, 50);      // Target std for each channel
};

/**
 * Resize image to fixed size with optional aspect ratio preservation
 * @param src Input image
 * @param targetSize Target dimension (image will be targetSize x targetSize)
 * @param maintainAspectRatio If true, pad with black; if false, stretch
 * @return Resized image
 */
cv::Mat resizeWithPadding(const cv::Mat& src, int targetSize, bool maintainAspectRatio);

/**
 * Apply CLAHE to enhance contrast
 * @param src Input image (BGR or grayscale)
 * @param clipLimit Contrast clip limit
 * @param tileSize Grid size for histogram equalization
 * @return Enhanced image
 */
cv::Mat applyCLAHE(const cv::Mat& src, double clipLimit, cv::Size tileSize);

/**
 * Normalize color channels to have specific mean and standard deviation
 * @param src Input BGR image
 * @param targetMean Target mean for each channel
 * @param targetStd Target standard deviation for each channel
 * @return Normalized image
 */
cv::Mat normalizeColorChannels(const cv::Mat& src, cv::Scalar targetMean, cv::Scalar targetStd);

/**
 * Complete normalization pipeline for a single image
 * @param src Input image
 * @param params Normalization parameters
 * @return Normalized image ready for feature extraction
 */
cv::Mat normalizeImage(const cv::Mat& src, const NormalizationParams& params);

/**
 * Process all images in a folder and save normalized versions
 * @param inputFolder Path to folder containing segmented mole images
 * @param outputFolder Path to folder where normalized images will be saved
 * @param params Normalization parameters
 * @return Number of images processed
 */
int processSegmentedImages(const std::string& inputFolder, 
                          const std::string& outputFolder,
                          const NormalizationParams& params);

#endif // IMAGE_NORMALIZATION_H

#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

/**
 * Crop image to non-background content (removes gray/black borders)
 * @param src Input image
 * @param backgroundThreshold Pixels below this value are considered background (default 50)
 * @return Cropped image with minimal background
 */
cv::Mat cropToContent(const cv::Mat& src, int backgroundThreshold = 50) {
    // Convert to grayscale for analysis
    cv::Mat gray;
    if (src.channels() == 3) {
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = src.clone();
    }
    
    // Threshold to find non-background pixels
    cv::Mat mask;
    cv::threshold(gray, mask, backgroundThreshold, 255, cv::THRESH_BINARY);
    
    // Find bounding box of non-zero pixels
    std::vector<cv::Point> points;
    cv::findNonZero(mask, points);
    
    if (points.empty()) {
        return src;  // No content found, return original
    }
    
    cv::Rect bbox = cv::boundingRect(points);
    
    // Add small margin (5%)
    int margin = std::max(bbox.width, bbox.height) * 0.05;
    bbox.x = std::max(0, bbox.x - margin);
    bbox.y = std::max(0, bbox.y - margin);
    bbox.width = std::min(src.cols - bbox.x, bbox.width + 2 * margin);
    bbox.height = std::min(src.rows - bbox.y, bbox.height + 2 * margin);
    
    return src(bbox).clone();
}

cv::Mat resizeWithPadding(const cv::Mat& src, int targetSize, bool maintainAspectRatio) {
    if (!maintainAspectRatio) {
        // Simple resize - stretch to fit
        cv::Mat resized;
        cv::resize(src, resized, cv::Size(targetSize, targetSize), 0, 0, cv::INTER_AREA);
        return resized;
    }
    
    // Maintain aspect ratio with padding
    int maxDim = std::max(src.rows, src.cols);
    float scale = static_cast<float>(targetSize) / maxDim;
    
    int newWidth = static_cast<int>(src.cols * scale);
    int newHeight = static_cast<int>(src.rows * scale);
    
    // Resize maintaining aspect ratio
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(newWidth, newHeight), 0, 0, cv::INTER_AREA);
    
    // Create black canvas
    cv::Mat canvas = cv::Mat::zeros(targetSize, targetSize, src.type());
    
    // Calculate padding to center the image
    int xOffset = (targetSize - newWidth) / 2;
    int yOffset = (targetSize - newHeight) / 2;
    
    // Copy resized image to center of canvas
    cv::Rect roi(xOffset, yOffset, newWidth, newHeight);
    resized.copyTo(canvas(roi));
    
    return canvas;
}

cv::Mat applyCLAHE(const cv::Mat& src, double clipLimit, cv::Size tileSize) {
    cv::Mat result;
    
    if (src.channels() == 1) {
        // Grayscale image - apply CLAHE directly
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(clipLimit, tileSize);
        clahe->apply(src, result);
    } else {
        // Color image - convert to LAB, apply to L channel, convert back
        cv::Mat lab;
        cv::cvtColor(src, lab, cv::COLOR_BGR2Lab);
        
        // Split channels
        std::vector<cv::Mat> labChannels;
        cv::split(lab, labChannels);
        
        // Apply CLAHE to L channel
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(clipLimit, tileSize);
        clahe->apply(labChannels[0], labChannels[0]);
        
        // Merge and convert back to BGR
        cv::merge(labChannels, lab);
        cv::cvtColor(lab, result, cv::COLOR_Lab2BGR);
    }
    
    return result;
}

cv::Mat normalizeColorChannels(const cv::Mat& src, cv::Scalar targetMean, cv::Scalar targetStd) {
    // Convert to float for precise calculations
    cv::Mat floatImg;
    src.convertTo(floatImg, CV_32F);
    
    // Split into channels
    std::vector<cv::Mat> channels;
    cv::split(floatImg, channels);
    
    // Normalize each channel
    for (int i = 0; i < channels.size(); i++) {
        cv::Scalar mean, stddev;
        cv::meanStdDev(channels[i], mean, stddev);
        
        // Avoid division by zero
        double currentStd = stddev[0] < 1.0 ? 1.0 : stddev[0];
        
        // Normalize: (x - mean) / std * targetStd + targetMean
        channels[i] = (channels[i] - mean[0]) / currentStd * targetStd[i] + targetMean[i];
        
        // Clamp to valid range [0, 255]
        cv::threshold(channels[i], channels[i], 255, 255, cv::THRESH_TRUNC);
        cv::threshold(channels[i], channels[i], 0, 0, cv::THRESH_TOZERO);
    }
    
    // Merge and convert back to 8-bit
    cv::Mat result;
    cv::merge(channels, result);
    result.convertTo(result, CV_8U);
    
    return result;
}

cv::Mat normalizeImage(const cv::Mat& src, const NormalizationParams& params) {
    if (src.empty()) {
        std::cerr << "Error: Empty input image" << std::endl;
        return cv::Mat();
    }
    
    cv::Mat result = src.clone();
    
    // Step 0: Crop to content (remove gray borders)
    result = cropToContent(result, 50);  // Pixels below 50 intensity = background
    
    // Step 1: Resize to fixed dimensions
    result = resizeWithPadding(result, params.targetSize, params.maintainAspectRatio);
    
    // Step 2: Apply CLAHE for contrast enhancement
    if (params.applyCLAHE) {
        result = applyCLAHE(result, params.claheClipLimit, params.claheTileSize);
    }
    
    // Step 3: Normalize color channels
    if (params.normalizeColor && result.channels() == 3) {
        result = normalizeColorChannels(result, params.targetMean, params.targetStd);
    }
    
    return result;
}

int processSegmentedImages(const std::string& inputFolder, 
                          const std::string& outputFolder,
                          const NormalizationParams& params) {
    
    // Create output folder if it doesn't exist
    if (!fs::exists(outputFolder)) {
        fs::create_directories(outputFolder);
    }
    
    int processedCount = 0;
    int errorCount = 0;
    
    std::cout << "Processing images from: " << inputFolder << std::endl;
    std::cout << "Saving normalized images to: " << outputFolder << std::endl;
    std::cout << "Target size: " << params.targetSize << "x" << params.targetSize << std::endl;
    std::cout << "Maintain aspect ratio: " << (params.maintainAspectRatio ? "Yes" : "No") << std::endl;
    std::cout << "Apply CLAHE: " << (params.applyCLAHE ? "Yes" : "No") << std::endl;
    std::cout << "Normalize color: " << (params.normalizeColor ? "Yes" : "No") << std::endl;
    std::cout << std::endl;
    
    // Iterate through all files in input folder
    for (const auto& entry : fs::directory_iterator(inputFolder)) {
        if (!entry.is_regular_file()) continue;
        
        std::string filepath = entry.path().string();
        std::string filename = entry.path().filename().string();
        
        // Check if file is an image (by extension)
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp") {
            continue;
        }
        
        // Load image
        cv::Mat img = cv::imread(filepath);
        
        if (img.empty()) {
            std::cerr << "Error loading: " << filename << std::endl;
            errorCount++;
            continue;
        }
        
        std::cout << "Processing: " << filename 
                  << " (" << img.cols << "x" << img.rows << ")" << std::flush;
        
        // Normalize image
        cv::Mat normalized = normalizeImage(img, params);
        
        if (normalized.empty()) {
            std::cerr << " - FAILED" << std::endl;
            errorCount++;
            continue;
        }
        
        // Save normalized image
        std::string outputPath = outputFolder + "/" + filename;
        if (cv::imwrite(outputPath, normalized)) {
            std::cout << " - OK" << std::endl;
            processedCount++;
        } else {
            std::cerr << " - Failed to save" << std::endl;
            errorCount++;
        }
    }
    
    std::cout << "\n=== Processing Complete ===" << std::endl;
    std::cout << "Successfully processed: " << processedCount << " images" << std::endl;
    if (errorCount > 0) {
        std::cout << "Errors: " << errorCount << std::endl;
    }
    
    return processedCount;
}


int main() {
    std::cout << "===============================================" << std::endl;
    std::cout << "  Skin Lesion Image Normalization Pipeline" << std::endl;
    std::cout << "===============================================" << std::endl;
    std::cout << std::endl;
    
    // Define input and output folders
    std::string inputFolder = R"segmented_images";
    std::string outputFolder = R"normalized_segmented_images";
    
    // Configure normalization parameters
    NormalizationParams params;
    
    // SPATIAL NORMALIZATION
    // Resize all images to 256x256 for consistent feature extraction
    // Using aspect ratio preservation to avoid distorting lesion shapes
    params.targetSize = 256;
    params.maintainAspectRatio = false;  // Pad with black instead of stretching
    
    // CONTRAST ENHANCEMENT
    // CLAHE (Contrast Limited Adaptive Histogram Equalization) enhances
    // local contrast while preventing over-amplification of noise
    // This helps standardize images taken under different lighting conditions
    params.applyCLAHE = true;
    params.claheClipLimit = 2.0;        // Limits contrast amplification
    params.claheTileSize = cv::Size(8, 8);  // 8x8 grid for local processing
    
    // COLOR NORMALIZATION
    // Standardizes color channels to have consistent mean and std deviation
    // This reduces the effect of different camera sensors and color temperatures
    params.normalizeColor = false;
    params.targetMean = cv::Scalar(128, 128, 128);  // Mid-range intensity
    params.targetStd = cv::Scalar(50, 50, 50);      // Moderate variance
    
    std::cout << "Configuration:" << std::endl;
    std::cout << "  Input folder:  " << inputFolder << std::endl;
    std::cout << "  Output folder: " << outputFolder << std::endl;
    std::cout << std::endl;
    
    std::cout << "Normalization settings:" << std::endl;
    std::cout << "  - Target size: " << params.targetSize << "x" << params.targetSize << std::endl;
    std::cout << "  - Maintain aspect ratio: " << (params.maintainAspectRatio ? "Yes (with padding)" : "No (stretch)") << std::endl;
    std::cout << "  - CLAHE enhancement: " << (params.applyCLAHE ? "Enabled" : "Disabled") << std::endl;
    std::cout << "  - Color normalization: " << (params.normalizeColor ? "Enabled" : "Disabled") << std::endl;
    std::cout << std::endl;
    
    std::cout << "Starting normalization process..." << std::endl;
    std::cout << "-----------------------------------------------" << std::endl;
    std::cout << std::endl;
    
    // Process all images
    int processedCount = processSegmentedImages(inputFolder, outputFolder, params);
    
    std::cout << std::endl;
    std::cout << "===============================================" << std::endl;
    if (processedCount > 0) {
        std::cout << "SUCCESS: Normalized " << processedCount << " images" << std::endl;
        std::cout << "Normalized images saved to:" << std::endl;
        std::cout << "  " << outputFolder << std::endl;
        std::cout << std::endl;
        std::cout << "Next steps:" << std::endl;
        std::cout << "  1. Verify normalized images look correct" << std::endl;
        std::cout << "  2. Run LBP feature extraction on normalized images" << std::endl;
        std::cout << "  3. Extract Fourier features" << std::endl;
        std::cout << "  4. Train classifier on extracted features" << std::endl;
    } else {
        std::cout << "ERROR: No images were processed" << std::endl;
        std::cout << "Please check:" << std::endl;
        std::cout << "  - Input folder exists and contains images" << std::endl;
        std::cout << "  - Image file formats are supported (jpg, png, bmp)" << std::endl;
        std::cout << "  - You have write permissions for output folder" << std::endl;
    }
    std::cout << "===============================================" << std::endl;
    
    return (processedCount > 0) ? 0 : 1;
}


// Example usage in main.cpp or your application:
/*
#include "imageNormalization.h"

int main() {
    // Set up normalization parameters
    NormalizationParams params;
    params.targetSize = 256;              // Resize to 256x256
    params.maintainAspectRatio = true;    // Use padding to maintain aspect ratio
    params.applyCLAHE = true;             // Apply contrast enhancement
    params.claheClipLimit = 2.0;
    params.claheTileSize = cv::Size(8, 8);
    params.normalizeColor = true;         // Normalize color channels
    params.targetMean = cv::Scalar(128, 128, 128);
    params.targetStd = cv::Scalar(50, 50, 50);
    
    // Process all images
    std::string inputFolder = "Segmented";
    std::string outputFolder = "Normalized";
    
    int count = processSegmentedImages(inputFolder, outputFolder, params);
    
    std::cout << "Normalized " << count << " images" << std::endl;
    
    return 0;
}
*/