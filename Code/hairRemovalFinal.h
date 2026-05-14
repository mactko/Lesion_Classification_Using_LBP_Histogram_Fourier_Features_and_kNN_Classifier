#ifndef HAIRREMOVAL_H
#define HAIRREMOVAL_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <omp.h>

// ============================================================================
// HELPER FUNCTIONS FOR E-SHAVER ALGORITHM
// ============================================================================

/**
 * Compute predominant hair orientation using Radon transform
 * 
 * @param gray Input grayscale image
 * @return Predominant angle in degrees (0-180)
 * 
 * Purpose: Determines whether to use horizontal or vertical Prewitt filters
 * based on the dominant direction of hair structures in the image.
 */
float computePredominantOrientation(const cv::Mat& gray);

/**
 * Apply Prewitt edge detection filter
 * 
 * @param gray Input grayscale image
 * @param horizontal True for horizontal edges (hairs < 45°), false for vertical (hairs > 45°)
 * @param size Filter size: 3 for standard 3x3 Prewitt (H1), 5 for extended 3x5 Prewitt (H2)
 * @return Edge-detected image (0-255)
 * 
 * Purpose: Detects hair edges. Two sizes are used:
 * - Size 3 (H1): Provides precise hair segments with fewer false positives
 * - Size 5 (H2): Captures complete hair structures but with more noise
 */
cv::Mat applyPrewittFilter(const cv::Mat& gray, bool horizontal, int size = 3);

/**
 * Select only structures longer than minimum length
 * 
 * @param mask Binary mask from edge detection
 * @param minLength Minimum structure length in pixels (default: 13 as per paper)
 * @return Filtered mask containing only long structures
 * 
 * Purpose: Filters out noise and short edges by checking 12 directional templates.
 * This ensures only hair-like elongated structures are kept.
 */
cv::Mat selectLongStructures(const cv::Mat& mask, int minLength = 13);

/**
 * Propagation algorithm to combine precise and complete masks
 * 
 * @param preciseMask Mask from 3x3 Prewitt (accurate segments, no noise)
 * @param completeMask Mask from 3x5 Prewitt (complete hairs, some noise)
 * @return Combined mask with complete hairs and minimal noise
 * 
 * Purpose: Uses precise mask as "seeds" and grows them to match complete
 * structures in the complete mask. This combines accuracy with completeness.
 */
cv::Mat propagateMask(const cv::Mat& preciseMask, const cv::Mat& completeMask);

/**
 * Separate dark and light hair masks based on edge direction shifts
 * 
 * @param combinedMask Input mask containing all detected hairs
 * @param edges Edge map from Prewitt filter
 * @param horizontal True if horizontal filter was used
 * @param darkMask Output mask for dark hairs
 * @param lightMask Output mask for light hairs
 * 
 * Purpose: Dark and light hairs create edges on opposite sides. This function
 * separates them so shift compensation can be applied correctly:
 * - Dark hairs: edges shift upward (horizontal) or rightward (vertical)
 * - Light hairs: edges shift downward (horizontal) or leftward (vertical)
 */
void separateDarkLightHairs(const cv::Mat& combinedMask, const cv::Mat& edges,
                            bool horizontal, cv::Mat& darkMask, cv::Mat& lightMask);

// ============================================================================
// MAIN HAIR REMOVAL FUNCTIONS
// ============================================================================

/**
 * Hybrid hair removal combining E-shaver and blackhat morphology
 * 
 * This function implements a dual approach:
 * 1. E-shaver algorithm (Kiani & Sharafat 2011): Best for thin and light-colored hairs
 * 2. Blackhat morphology: Best for thick dark hairs
 * 
 * The masks from both methods are combined (OR operation) to achieve
 * comprehensive hair removal across all hair types.
 * 
 * @param src Input BGR image
 * @param eshaverThreshold Threshold for Prewitt edge detection (10-30)
 *                         Lower values detect fainter hairs but increase false positives
 * @param minHairLength Minimum hair length in pixels (10-20)
 *                      Structures shorter than this are considered noise
 * @param blackhatKernel Kernel size for blackhat morphology (9-17)
 *                       Larger values detect thicker dark hairs
 * @param blackhatThreshold Binary threshold for blackhat result (5-15)
 *                          Lower values are more sensitive
 * @param closingSize Morphological closing kernel size (3-9)
 *                    Connects broken hair segments and fills small gaps
 * @param openingSize Morphological opening kernel size (1-3)
 *                    Removes small noise and smooths boundaries
 * @param minArea Minimum connected component area in pixels (20-100)
 *                Components smaller than this are removed as noise
 * @param inpaintRadius Inpainting radius (3-7)
 *                      Larger values create smoother, more natural-looking fills
 * @param enableCLAHE Enable contrast-limited adaptive histogram equalization
 *                    Recommended: true for images with varying contrast
 * @param finalMask Optional output parameter - returns the final binary hair mask
 * @return Hair-removed image
 **/

cv::Mat hybridHairRemoval(const cv::Mat& src,
                          int eshaverThreshold,
                          int minHairLength,
                          int blackhatKernel,
                          int blackhatThreshold,
                          int closingSize,
                          int openingSize,
                          int minArea,
                          int inpaintRadius,
                          bool enableCLAHE,
                          cv::Mat* finalMask = nullptr);

/**
 * Simple hair removal using blackhat morphology (your original implementation)
 * 
 * This is a simplified version that uses only the blackhat transform.
 * Best for images with predominantly thick, dark hairs.
 * For comprehensive removal including thin/light hairs, use hybridHairRemoval instead.
 * 
 * @param src Input BGR image
 * @param kernelSize Blackhat kernel size (9-17)
 * @param thresholdValue Binary threshold (5-15)
 * @param closingSize Morphological closing size (3-9)
 * @param openingSize Morphological opening size (1-3)
 * @param minHairArea Minimum area to keep (20-100)
 * @param inpaintRadius Inpainting radius (3-7)
 * @param hairMask Optional output parameter - returns the hair mask
 * @return Hair-removed image
 */
cv::Mat removeHairWithInpaint(const cv::Mat& src,
                              int kernelSize,
                              int thresholdValue,
                              int closingSize,
                              int openingSize,
                              int minHairArea,
                              int inpaintRadius,
                              cv::Mat* hairMask = nullptr);

// ============================================================================
// PARAMETER PRESETS FOR COMMON USE CASES
// ============================================================================

/**
 * Parameter preset structures for different image types
 * Use these as starting points and fine-tune based on your specific dataset
 */

struct HairRemovalParams {
    // E-shaver parameters
    int eshaverThreshold;
    int minHairLength;
    
    // Blackhat parameters
    int blackhatKernel;
    int blackhatThreshold;
    
    // Combination parameters
    int closingSize;
    int openingSize;
    int minArea;
    int inpaintRadius;
    bool enableCLAHE;
};

/**
 * Get resolution scale factor relative to standard 1000x1000 images
 * @param img Input image
 * @return Scale factor (e.g., 4.0 for 4000x4000 image)
 */
float getResolutionScaleFactor(const cv::Mat& img);

/**
 * Scaled parameter structure
 */
struct ScaledParams {
    int eshaverThreshold;
    int minHairLength;
    int blackhatKernel;
    int blackhatThreshold;
    int closingSize;
    int openingSize;
    int minArea;
    int inpaintRadius;
};

/**
 * Scale parameters based on image resolution
 * @param img Input image
 * @param baseParams Base parameters for standard resolution
 * @return Scaled parameters appropriate for image resolution
 */
ScaledParams scaleParameters(const cv::Mat& img, const HairRemovalParams& baseParams);

/**
 * OPTIMIZED hybrid hair removal with automatic parameter scaling
 * 
 * Optimizations:
 * - Automatically scales parameters based on image resolution
 * - Downsamples for hair detection (4-16x speedup)
 * - Upscales mask to original resolution
 * - Inpaints at full resolution for quality
 * - OpenMP parallelization
 * 
 * For 6000x4000 images, expect ~15-30 second processing time
 * vs 2-5 minutes for unoptimized version
 * 
 * @param src Input BGR image (any resolution)
 * @param eshaverThreshold Threshold for edge detection (10-30) - base value for 1000x1000
 * @param minHairLength Minimum hair length (10-20) - auto-scaled
 * @param blackhatKernel Blackhat kernel (9-17) - auto-scaled
 * @param blackhatThreshold Blackhat threshold (5-15)
 * @param closingSize Closing kernel (3-9) - auto-scaled
 * @param openingSize Opening kernel (1-3) - auto-scaled
 * @param minArea Minimum area (20-100) - auto-scaled quadratically
 * @param inpaintRadius Inpaint radius (3-7) - auto-scaled
 * @param enableCLAHE Enable contrast enhancement
 * @param finalMask Optional output mask
 * @return Hair-removed image at original resolution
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
                                   cv::Mat* finalMask = nullptr);

#endif // HAIRREMOVAL_H