#include "hairRemovalFinal.h"
#include <cmath>

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

/**
 * Calculate resolution scale factor relative to standard dermoscopic images
 * Standard size is typically around 1000x1000 pixels
 * @param img Input image
 * @return Scale factor (e.g., 2.0 for 2000x2000 image)
 */

float getResolutionScaleFactor(const cv::Mat& img) {
    const float STANDARD_SIZE = 1000.0f;
    float avgDimension = (img.rows + img.cols) / 2.0f;
    return avgDimension / STANDARD_SIZE;
}

ScaledParams scaleParameters(const cv::Mat& img, const HairRemovalParams& baseParams) {
    float scale = getResolutionScaleFactor(img);
    
    ScaledParams scaled;
    // Lengths and sizes scale linearly with resolution
    scaled.minHairLength = static_cast<int>(baseParams.minHairLength * scale);
    scaled.blackhatKernel = static_cast<int>(baseParams.blackhatKernel * scale);
    scaled.closingSize = static_cast<int>(baseParams.closingSize * scale);
    scaled.openingSize = static_cast<int>(baseParams.openingSize * scale);
    scaled.inpaintRadius = static_cast<int>(baseParams.inpaintRadius * scale);
    
    // Area scales quadratically (width × height)
    scaled.minArea = static_cast<int>(baseParams.minArea * scale * scale);
    
    // Thresholds don't scale with resolution
    scaled.eshaverThreshold = baseParams.eshaverThreshold;
    scaled.blackhatThreshold = baseParams.blackhatThreshold;
    
    std::cout << "Resolution scale factor: " << scale << std::endl;
    std::cout << "Scaled minHairLength: " << scaled.minHairLength << std::endl;
    std::cout << "Scaled minArea: " << scaled.minArea << std::endl;
    
    return scaled;
}

void protectDarkRegions(cv::Mat& blackhatMask, const cv::Mat& gray) {
    // Find very dark regions (likely moles)
    cv::Mat darkRegions;
    cv::threshold(gray, darkRegions, 80, 255, cv::THRESH_BINARY_INV);
    
    // Dilate to cover mole boundaries
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15));
    cv::dilate(darkRegions, darkRegions, kernel);
    
    // Remove dark regions from blackhat mask
    blackhatMask.setTo(0, darkRegions);
}


/**
 * Compute Radon transform to find predominant hair orientation
 * Returns angle in degrees (0-180)
 */
float computePredominantOrientation(const cv::Mat& gray) {
    const int numAngles = 180;
    std::vector<double> variances(numAngles);
    
    cv::Point2f center(gray.cols / 2.0f, gray.rows / 2.0f);
    
    // For each angle, compute projection and its variance
    for (int angle = 0; angle < numAngles; angle+=5) {
        std::vector<double> projection;
        double theta = angle * CV_PI / 180.0;
        
        // Compute projection along this angle
        for (int offset = -std::max(gray.rows, gray.cols); 
             offset < std::max(gray.rows, gray.cols); offset++) {
            double sum = 0;
            int count = 0;
            
            // Sample points along the line perpendicular to theta
            for (int t = 0; t < std::max(gray.rows, gray.cols); t+=2) {
                int x = static_cast<int>(center.x + offset * cos(theta) + t * cos(theta + CV_PI/2));
                int y = static_cast<int>(center.y + offset * sin(theta) + t * sin(theta + CV_PI/2));
                
                if (x >= 0 && x < gray.cols && y >= 0 && y < gray.rows) {
                    sum += gray.at<uchar>(y, x);
                    count++;
                }
            }
            
            if (count > 0) {
                projection.push_back(sum / count);
            }
        }
        
        // Compute variance of projection
        if (!projection.empty()) {
            double mean = 0;
            for (double val : projection) mean += val;
            mean /= projection.size();
            
            double variance = 0;
            for (double val : projection) {
                variance += (val - mean) * (val - mean);
            }
            variances[angle] = variance / projection.size();
        }
    }
    
    // Find angle with maximum variance
    int maxIdx = std::max_element(variances.begin(), variances.end()) - variances.begin();
    return static_cast<float>(maxIdx);
}

/**
 * Apply Prewitt filter in specified orientation
 * horizontal = true: detects horizontal edges (for hairs < 45°)
 * horizontal = false: detects vertical edges (for hairs > 45°)
 * size = 3: standard 3x3 Prewitt
 * size = 5: extended 3x5 Prewitt for better hair detection
 */
cv::Mat applyPrewittFilter(const cv::Mat& gray, bool horizontal, int size) {
    cv::Mat kernel;
    
    if (horizontal) {
        if (size == 3) {
            // Standard 3x3 horizontal Prewitt: H1
            kernel = (cv::Mat_<float>(3, 3) << 
                1, 1, 1,
                0, 0, 0,
                -1, -1, -1);
        } else {
            // Extended 3x5 horizontal Prewitt: H2
            kernel = (cv::Mat_<float>(3, 5) << 
                1, 1, 1, 1, 1,
                0, 0, 0, 0, 0,
                -1, -1, -1, -1, -1);
        }
    } else {
        if (size == 3) {
            // Standard 3x3 vertical Prewitt: H1^T
            kernel = (cv::Mat_<float>(3, 3) << 
                1, 0, -1,
                1, 0, -1,
                1, 0, -1);
        } else {
            // Extended 5x3 vertical Prewitt: H2^T
            kernel = (cv::Mat_<float>(5, 3) << 
                1, 0, -1,
                1, 0, -1,
                1, 0, -1,
                1, 0, -1,
                1, 0, -1);
        }
    }
    
    cv::Mat result;
    cv::filter2D(gray, result, CV_32F, kernel);
    
    // Convert to absolute values
    result = cv::abs(result);
    
    // Normalize to 0-255
    cv::normalize(result, result, 0, 255, cv::NORM_MINMAX);
    result.convertTo(result, CV_8U);
    
    return result;
}

/**
 * Select structures longer than minLength pixels
 * Uses 12 directional templates as described in paper (Fig. 4)
 * These are lines passing through center of 13x13 window
 */
cv::Mat selectLongStructures(const cv::Mat& mask, int minLength) {
    cv::Mat result = cv::Mat::zeros(mask.size(), CV_8U);
    
    // Define 12 line orientations (angles from 0 to 165 degrees in 15° steps)
    // Each line has minLength pixels
    std::vector<std::vector<cv::Point>> lineTemplates;
    
    for (int angle = 0; angle < 180; angle += 15) {
        std::vector<cv::Point> line;
        double theta = angle * CV_PI / 180.0;
        int halfLen = minLength / 2;
        
        for (int t = -halfLen; t <= halfLen; t++) {
            int dx = static_cast<int>(t * cos(theta));
            int dy = static_cast<int>(t * sin(theta));
            line.push_back(cv::Point(dx, dy));
        }
        lineTemplates.push_back(line);
    }
    
    // For each pixel, check if it's part of a long structure
    for (int y = minLength; y < mask.rows - minLength; y++) {
        for (int x = minLength; x < mask.cols - minLength; x++) {
            if (mask.at<uchar>(y, x) == 0) continue;
            
            // Check each orientation
            for (const auto& line : lineTemplates) {
                int validPixels = 0;
                
                for (const auto& offset : line) {
                    int nx = x + offset.x;
                    int ny = y + offset.y;
                    
                    if (nx >= 0 && nx < mask.cols && ny >= 0 && ny < mask.rows) {
                        if (mask.at<uchar>(ny, nx) > 0) {
                            validPixels++;
                        }
                    }
                }
                
                // If most pixels in this direction are set, this is a long structure
                if (validPixels >= minLength * 0.7) {
                    result.at<uchar>(y, x) = 255;
                    break;
                }
            }
        }
    }
    
    return result;
}

/**
 * Propagation algorithm: Combines precise mask (from 3x3 filter) 
 * with complete mask (from 3x5 filter)
 * 
 * Strategy: Use 3x3 mask as "seeds", grow them to match structures in 3x5 mask
 */
cv::Mat propagateMask(const cv::Mat& preciseMask, const cv::Mat& completeMask) {
    cv::Mat result = preciseMask.clone();
    cv::Mat labels, stats, centroids;
    
    // Find connected components in precise mask (these are reliable hair segments)
    int nComponents = cv::connectedComponentsWithStats(preciseMask, labels, stats, centroids);
    
    // For each component in precise mask, expand it using complete mask
    for (int i = 1; i < nComponents; i++) {
        // Get bounding box of this component
        int left = stats.at<int>(i, cv::CC_STAT_LEFT);
        int top = stats.at<int>(i, cv::CC_STAT_TOP);
        int width = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int height = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        
        // Expand search region
        int margin = 5;
        cv::Rect roi(std::max(0, left - margin), 
                     std::max(0, top - margin),
                     std::min(width + 2*margin, result.cols - left + margin),
                     std::min(height + 2*margin, result.rows - top + margin));
        
        // Find pixels in complete mask that connect to this component
        cv::Mat componentMask = (labels == i);
        cv::Mat dilated;
        cv::dilate(componentMask, dilated, cv::Mat(), cv::Point(-1,-1), 3);
        
        // Copy connected pixels from complete mask
        cv::Mat connected = completeMask & dilated;
        result = result | connected;
    }
    
    return result;
}

/**
 * Separate dark and light hair masks based on edge direction
 * Dark hairs: edges shift upward (horizontal) or rightward (vertical)
 * Light hairs: edges shift downward (horizontal) or leftward (vertical)
 */
void separateDarkLightHairs(const cv::Mat& combinedMask, const cv::Mat& edges,
                            bool horizontal, cv::Mat& darkMask, cv::Mat& lightMask) {
    darkMask = cv::Mat::zeros(combinedMask.size(), CV_8U);
    lightMask = cv::Mat::zeros(combinedMask.size(), CV_8U);
    
    int shiftAmount = 1;  // Number of pixels to check for shift
    
    for (int y = shiftAmount; y < combinedMask.rows - shiftAmount; y++) {
        for (int x = shiftAmount; x < combinedMask.cols - shiftAmount; x++) {
            if (combinedMask.at<uchar>(y, x) == 0) continue;
            
            if (horizontal) {
                // Check if edge is stronger above (dark) or below (light)
                uchar above = edges.at<uchar>(y - shiftAmount, x);
                uchar below = edges.at<uchar>(y + shiftAmount, x);
                
                if (above > below) {
                    darkMask.at<uchar>(y, x) = 255;
                } else {
                    lightMask.at<uchar>(y, x) = 255;
                }
            } else {
                // Check if edge is stronger right (dark) or left (light)
                uchar right = edges.at<uchar>(y, x + shiftAmount);
                uchar left = edges.at<uchar>(y, x - shiftAmount);
                
                if (right > left) {
                    darkMask.at<uchar>(y, x) = 255;
                } else {
                    lightMask.at<uchar>(y, x) = 255;
                }
            }
        }
    }
}

// ============================================================================
// MAIN HYBRID HAIR REMOVAL FUNCTION
// ============================================================================

/**
 * PROPERLY OPTIMIZED hybrid hair removal with effective parallelization
 */
cv::Mat hybridHairRemovalOptimized(const cv::Mat& src,
                                   int eshaverThreshold,
                                   int minHairLength,
                                   int blackhatKernel,
                                   int blackhatThreshold,
                                   int closingSize,
                                   int openingSize,
                                   int minArea,
                                   int inpaintRadius,
                                   bool enableCLAHE,
                                   cv::Mat* finalMask) {
    
    auto startTime_full = cv::getTickCount();
    
    // ========================================================================
    // Parameter scaling 
    // ========================================================================
    
    float scale = getResolutionScaleFactor(src);
    minHairLength = static_cast<int>(minHairLength * scale);
    blackhatKernel = static_cast<int>(blackhatKernel * scale);
    closingSize = static_cast<int>(closingSize * scale);
    openingSize = static_cast<int>(openingSize * scale);
    minArea = static_cast<int>(minArea * scale * scale);
    inpaintRadius = static_cast<int>(inpaintRadius * scale);
    
    // ========================================================================
    // Downsampling 
    // ========================================================================
    
    const int TARGET_MAX_DIM = 1500;
    float downsampleFactor = 1.0f;
    cv::Mat workingImage = src;
    
    int maxDim = std::max(src.rows, src.cols);
    if (maxDim > TARGET_MAX_DIM) {
        downsampleFactor = static_cast<float>(TARGET_MAX_DIM) / maxDim;
        cv::resize(src, workingImage, cv::Size(), downsampleFactor, downsampleFactor, cv::INTER_AREA);
        
        minHairLength = std::max(10, static_cast<int>(minHairLength * downsampleFactor));
        blackhatKernel = std::max(9, static_cast<int>(blackhatKernel * downsampleFactor));
        if (blackhatKernel % 2 == 0) blackhatKernel++;
        closingSize = std::max(3, static_cast<int>(closingSize * downsampleFactor));
        if (closingSize % 2 == 0) closingSize++;
        openingSize = std::max(1, static_cast<int>(openingSize * downsampleFactor));
        if (openingSize % 2 == 0) openingSize++;
        minArea = std::max(20, static_cast<int>(minArea * downsampleFactor * downsampleFactor));
        
        //std::cout << "Downsampled to: " << workingImage.cols << "x" << workingImage.rows << std::endl;
    }
    
    // ========================================================================
    // STEP 1: Preprocessing
    // ========================================================================
    
    cv::Mat gray;
    cv::cvtColor(workingImage, gray, cv::COLOR_BGR2GRAY);
    
    cv::Mat enhanced = gray.clone();
    if (enableCLAHE) {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
        clahe->apply(gray, enhanced);
    }
    
    // ========================================================================
    // STEP 2: E-shaver - PARALLELIZED PREWITT FILTERING
    // ========================================================================

    float orientation = computePredominantOrientation(enhanced);
    bool useHorizontal = (orientation < 45 || orientation > 135);
    
    // PARALLEL: Apply both Prewitt filters simultaneously
    cv::Mat prewitt3, prewitt5;
    
    #pragma omp parallel sections
    {
        #pragma omp section
        {
            prewitt3 = applyPrewittFilter(enhanced, useHorizontal, 3);
        }
        #pragma omp section
        {
            prewitt5 = applyPrewittFilter(enhanced, useHorizontal, 5);
        }
    }
    
    // PARALLEL: Threshold both masks
    cv::Mat mask3, mask5;

    #pragma omp parallel sections
    {
        #pragma omp section
        {
            cv::threshold(prewitt3, mask3, eshaverThreshold, 255, cv::THRESH_BINARY);
        }
        #pragma omp section
        {
            cv::threshold(prewitt5, mask5, eshaverThreshold, 255, cv::THRESH_BINARY);
        }
    }
    
    // PARALLEL: Select long structures in both masks
    cv::Mat longStruct3, longStruct5;

    #pragma omp parallel sections
    {
        #pragma omp section
        {
            longStruct3 = selectLongStructures(mask3, minHairLength);
        }
        #pragma omp section
        {
            longStruct5 = selectLongStructures(mask5, minHairLength);
        }
    }
    
    // PARALLEL: TAT (Threshold-Average-Threshold) on both
    cv::Mat averaged3, averaged5;
    #pragma omp parallel sections
    {
        #pragma omp section
        {
            cv::blur(longStruct3, averaged3, cv::Size(3, 3));
            cv::threshold(averaged3, longStruct3, 50, 255, cv::THRESH_BINARY);
        }
        #pragma omp section
        {
            cv::blur(longStruct5, averaged5, cv::Size(3, 3));
            cv::threshold(averaged5, longStruct5, 50, 255, cv::THRESH_BINARY);
        }
    }

    // Propagation (sequential - depends on previous results)
    cv::Mat eshaverMask = propagateMask(longStruct3, longStruct5);
    //printf("Done with mask propagation!");
    // Separate dark/light hairs
    cv::Mat darkHairs, lightHairs;

    separateDarkLightHairs(eshaverMask, prewitt3, useHorizontal, darkHairs, lightHairs);

    //printf("Done with dark/light separation!");
    // PARALLEL: Shift both dark and light hair masks
    cv::Mat shiftedDark, shiftedLight;

    #pragma omp parallel sections
    {
        #pragma omp section
        {
            if (useHorizontal) {
                cv::Mat M_dark = (cv::Mat_<double>(2, 3) << 1, 0, 0, 0, 1, -1);
                cv::warpAffine(darkHairs, shiftedDark, M_dark, darkHairs.size());
            } else {
                cv::Mat M_dark = (cv::Mat_<double>(2, 3) << 1, 0, 1, 0, 1, 0);
                cv::warpAffine(darkHairs, shiftedDark, M_dark, darkHairs.size());
            }
        }
        #pragma omp section
        {
            if (useHorizontal) {
                cv::Mat M_light = (cv::Mat_<double>(2, 3) << 1, 0, 0, 0, 1, 1);
                cv::warpAffine(lightHairs, shiftedLight, M_light, lightHairs.size());
            } else {
                cv::Mat M_light = (cv::Mat_<double>(2, 3) << 1, 0, -1, 0, 1, 0);
                cv::warpAffine(lightHairs, shiftedLight, M_light, lightHairs.size());
            }
        }
    }
    //printf("Done with warping!");
    eshaverMask = shiftedDark | shiftedLight;
    
    // ========================================================================
    // STEP 3: Blackhat approach - PARALLEL with E-shaver
    // ========================================================================
    
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, 
                                               cv::Size(blackhatKernel, blackhatKernel));
    cv::Mat blackhat;
    cv::morphologyEx(enhanced, blackhat, cv::MORPH_BLACKHAT, kernel);
    
    cv::Mat blackhatMask;
    cv::threshold(blackhat, blackhatMask, blackhatThreshold, 255, cv::THRESH_BINARY);
    protectDarkRegions(blackhatMask, gray);

    // ========================================================================
    // STEP 4: Combine masks
    // ========================================================================
    
    cv::Mat combinedMask = eshaverMask | blackhatMask;
    //cv::imwrite("blackhatMask.png", blackhatMask);
    //cv::imwrite("eshaverMask.png", eshaverMask);
    
    // ========================================================================
    // STEP 5: Filter by area (remove noise)
    // ========================================================================

    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(combinedMask, labels, stats, centroids);
    
    // Create vector of valid component IDs (no race condition)
    std::vector<int> validComponents;
    validComponents.reserve(n);

    for (int i = 1; i < n; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area >= minArea) {
            validComponents.push_back(i);
        }
    }
    
    cv::Mat filtered = cv::Mat::zeros(combinedMask.size(), CV_8U);

    for (int i = 1; i < n; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area >= minArea) {
            filtered.setTo(255, labels == i);  
        }
    }
    
    // ========================================================================
    // STEP 6: Morphological cleanup 
    // ========================================================================
    
    cv::Mat cleanMask = filtered;
    
    if (closingSize > 0) {
        cv::Mat closingKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, 
                                                           cv::Size(closingSize, closingSize));
        cv::morphologyEx(cleanMask, cleanMask, cv::MORPH_CLOSE, closingKernel);
    }
    
    if (openingSize > 0) {
        cv::Mat openKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, 
                                                         cv::Size(openingSize, openingSize));
        cv::morphologyEx(cleanMask, cleanMask, cv::MORPH_OPEN, openKernel);
    }
    
    // ========================================================================
    // STEP 7: Upscale and inpaint
    // ========================================================================

    cv::Mat fullResMask;
    if (downsampleFactor < 1.0f) {
        cv::resize(cleanMask, fullResMask, src.size(), 0, 0, cv::INTER_LINEAR);
        cv::threshold(fullResMask, fullResMask, 127, 255, cv::THRESH_BINARY);
    } else {
        fullResMask = cleanMask;
    }
    
    cv::Mat dilatedMask;
    int fullResDilateSize = std::max(3, static_cast<int>(3 * scale));
    cv::Mat dilateKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, 
                                                      cv::Size(fullResDilateSize, fullResDilateSize));
    cv::dilate(fullResMask, dilatedMask, dilateKernel);
    
    //cv::imwrite("Dilated_mask.png", dilatedMask);
    
    
    int fullResInpaintRadius = std::max(3, static_cast<int>(inpaintRadius * scale));

    // CRITICAL: Cap the radius at 25 (or even 15 for faster results)
    fullResInpaintRadius = std::min(fullResInpaintRadius, 2);

    cv::Mat result;
    //std::cout << "\n Full resolution inpaint radius " << fullResInpaintRadius  << std::endl;
    cv::inpaint(src, dilatedMask, result, fullResInpaintRadius, cv::INPAINT_TELEA);
    
    if (finalMask != nullptr) {
        *finalMask = dilatedMask.clone();
    }
    
    // ========================================================================
    // Performance reporting
    // ========================================================================
    
    auto endTime = cv::getTickCount();
    double processingTime = (endTime - startTime_full) / cv::getTickFrequency();
    //std::cout << "Total processing time: " << processingTime << " seconds" << std::endl;

    cv::imwrite("mask_blackhat.png", blackhatMask);
    cv::imwrite("mask_eshaver.png", eshaverMask);
    
    return result;
}