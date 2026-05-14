#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <omp.h>
#include "hairRemoval.h"

using namespace cv;
using namespace std;

/**
 * Crop segmented image to lesion bounding box with margin
 * @param img Original segmented image (with mask applied)
 * @param mask Binary segmentation mask
 * @param marginPercent Percentage of bounding box to add as margin (default 10%)
 * @return Cropped image containing only lesion with margin
 */
Mat cropToLesion(const Mat &img, const Mat &mask, double marginPercent = 0.10)
{
    // Find contours in mask
    vector<vector<Point>> contours;
    findContours(mask.clone(), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    if (contours.empty())
    {
        return img; // Return original if no contours found
    }

    // Get bounding box of largest contour (or all contours combined)
    Rect bbox = boundingRect(contours[0]);

    // Add margin
    int maxDim = max(bbox.width, bbox.height);
    int margin = static_cast<int>(maxDim * marginPercent);

    bbox.x = max(0, bbox.x - margin);
    bbox.y = max(0, bbox.y - margin);
    bbox.width = min(img.cols - bbox.x, bbox.width + 2 * margin);
    bbox.height = min(img.rows - bbox.y, bbox.height + 2 * margin);

    // Crop image to bounding box
    return img(bbox).clone();
}

Mat segmentLesion(const Mat &img, bool &isValid)
{
    isValid = false; // assume failure until proven otherwise

    // --------------------------------------
    // 0. GRAYSCALE OTSU THRESHOLDING
    // --------------------------------------
    Mat gray;
    cvtColor(img, gray, COLOR_BGR2GRAY);
    Mat mask;
    threshold(gray, mask, 0, 255, THRESH_BINARY + THRESH_OTSU);

    // --------------------------------------
    // 1. CONNECTED COMPONENT ANALYSIS
    // --------------------------------------
    Mat labels, stats, centroids;
    int n = connectedComponentsWithStats(mask, labels, stats, centroids);

    // --------------------------------------
    // 2. MORPHOLOGICAL-AREA FILTERING
    // --------------------------------------
    Mat filteredMask = Mat::zeros(mask.size(), CV_8UC1);

    int minArea = img.total() * 0.02;
    for (int i = 1; i < n; i++)
    {
        int area = stats.at<int>(i, CC_STAT_AREA);
        if (area >= minArea)
        {
            filteredMask.setTo(255, labels == i);
        }
    }
    mask = filteredMask;

    // --------------------------------------
    // 3. ITERATIVE MORPHOLOGICAL OPEN-CLOSE
    // --------------------------------------
    for (int k = 7; k >= 3; k -= 2)
    {
        Mat se = getStructuringElement(MORPH_ELLIPSE, Size(k, k));
        morphologyEx(mask, mask, MORPH_CLOSE, se);
        morphologyEx(mask, mask, MORPH_OPEN, se);
    }

    // --------------------------------------
    // 4 FILL INTERNAL HOLES
    // --------------------------------------
    Mat maskInv = ~mask;
    floodFill(maskInv, Point(0, 0), Scalar(0));
    mask = mask | ~maskInv;

    // --------------------------------------
    // 5. OPTIONAL: CENTRAL ELLIPTICAL MASK
    // --------------------------------------
    Mat ellipseMask = Mat::zeros(img.size(), CV_8UC1);
    Point center(img.cols / 2, img.rows / 2);
    Size axes(img.cols * 0.4, img.rows * 0.4);
    ellipse(ellipseMask, center, axes, 0, 0, 360, Scalar(255), -1);
    Mat largestMask = mask & ellipseMask;

    // --------------------------------------
    // 6. ADAPTIVE POLARITY CHECK
    // --------------------------------------
    Mat labels2, stats2, centroids2;
    int n2 = connectedComponentsWithStats(largestMask, labels2, stats2, centroids2);

    if (n2 > 1)
    {
        int maxArea = 0;
        int maxLabel = 0;
        for (int i = 1; i < n2; i++)
        {
            int area = stats2.at<int>(i, CC_STAT_AREA);
            if (area > maxArea)
            {
                maxArea = area;
                maxLabel = i;
            }
        }

        Mat singleComponent = Mat::zeros(largestMask.size(), CV_8UC1);
        singleComponent.setTo(255, labels2 == maxLabel);

        double meanIntensity = mean(singleComponent)[0];

        if (meanIntensity < 127)
        {
            largestMask = 255 - largestMask;
            largestMask = largestMask & ellipseMask;
        }
    }

    // --------------------------------------
    // 6.5 REMOVE TINY ARTIFACTS (KEEP LARGE LESIONS)
    // --------------------------------------
    Mat labels3, stats3, centroids3;
    int n3 = connectedComponentsWithStats(largestMask, labels3, stats3, centroids3);

    if (n3 > 1)
    {
        Mat cleanMask = Mat::zeros(largestMask.size(), CV_8UC1);

        // Keep all components that are "large enough" (not tiny artifacts)
        int minLesionSize = img.total() * 0.005; // 0.5% of image

        for (int i = 1; i < n3; i++)
        {
            int area = stats3.at<int>(i, CC_STAT_AREA);
            if (area >= minLesionSize)
            {
                cleanMask.setTo(255, labels3 == i); // keep this component
            }
        }

        largestMask = cleanMask;
    }

    // --------------------------------------
    // 7. VALIDATE SEGMENTATION
    // --------------------------------------
    int nonZeroPixels = countNonZero(largestMask);
    double lesionRatio = (double)nonZeroPixels / img.total();

    // Check 1: Reasonable size (not too small, not too large)
    if (lesionRatio < 0.003 || lesionRatio > 0.80)
    {
        cout << "[WARNING] Problem 1 - emtpy mask, lesion ratio: ." << lesionRatio << endl;
        return Mat::zeros(img.size(), CV_8UC1);
    }

    // Check 2: Not just the ellipse mask (failed segmentation)
    double ellipsePixels = countNonZero(ellipseMask);
    double maskSimilarity = abs(nonZeroPixels - ellipsePixels) / ellipsePixels;
    if (maskSimilarity < 0.05)
    { // less than 5% difference = just ellipse
        cout << "[WARNING] Problem 2 - ellipse mask." << endl;
        return Mat::zeros(img.size(), CV_8UC1);
    }

    // Segmentation successful!
    isValid = true;
    return largestMask;
}

int main(int argc, char **argv)
{
    // Check command line arguments
    if (argc < 2)
    {
        cout << "Usage: " << argv[0] << " <input_folder>" << endl;
        cout << "Example: " << argv[0] << " ./mole_images" << endl;
        return -1;
    }

    string inputFolder = argv[1];
    string masksFolder = "store_masks_folder";
    string segmentedFolder = "store_segmented_images_folder";
    string hairFolder = "store_hair_removed_images_folder";

    // Supported image extensions
    vector<string> extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"};

    int processedCount = 0;
    int successCount = 0;
    int failedCount = 0;

    cout << "Processing images from: " << inputFolder << endl;
    cout << "Output folders: " << masksFolder << " and " << segmentedFolder << endl;
    cout << "----------------------------------------" << endl;

    // Get list of files using OpenCV's glob
    vector<String> files;
    string pattern = inputFolder + "/*.*";
    glob(pattern, files, false);

// Iterate through all files
#pragma omp parallel for
    for (const auto &filepath : files)
    {
        // Extract filename and extension
        size_t lastSlash = filepath.find_last_of("/\\");
        size_t lastDot = filepath.find_last_of(".");

        if (lastDot == string::npos)
            continue;

        string fullFilename = (lastSlash != string::npos) ? filepath.substr(lastSlash + 1) : filepath;
        string extension = filepath.substr(lastDot);
        string filename = fullFilename.substr(0, fullFilename.length() - extension.length());

        // Convert extension to lowercase for comparison
        string extLower = extension;
        transform(extLower.begin(), extLower.end(), extLower.begin(), ::tolower);

        // Check if file has a valid image extension
        if (find(extensions.begin(), extensions.end(), extLower) == extensions.end())
        {
            continue;
        }

        cout << "Processing: " << fullFilename << "... ";

        // Read the image
        Mat img = imread(filepath);
        if (img.empty())
        {
            cout << "FAILED (could not read)" << endl;
            failedCount++;
            continue;
        }

        // Run segmentation
        bool isValid = false;
        Mat hairMask;
        // For 6000x4000 images - use base parameters, they'll auto-scale
        cv::Mat hairRemoved = hybridHairRemovalOptimized(img,
                                                         20,   // eshaverThreshold - will stay at 15
                                                         20,   // minHairLength - will scale to ~78 for 6000x4000
                                                         6,    // blackhatKernel - will scale to ~72
                                                         45,   // blackhatThreshold - stays at 10
                                                         1,    // closingSize - will scale to ~30
                                                         1,    // openingSize - will scale to ~12
                                                         100,  // minArea - will scale to ~1080 (quadratic!)
                                                         1,    // inpaintRadius - will scale to ~30
                                                         true, // CLAHE
                                                         &hairMask);

        Mat mask = segmentLesion(hairRemoved, isValid);

        if (!isValid || mask.empty())
        {
            cout << "FAILED (segmentation failed)" << endl;
            failedCount++;
            continue;
        }

        // Create segmented image (apply mask to original)
        Mat segmented;
        hairRemoved.copyTo(segmented, mask);

        // CROP TO LESION BOUNDING BOX
        // Mat croppedSegmented = cropToLesion(segmented, mask, 0.10);  // 10% margin

        Mat croppedSegmented = cropToLesion(hairRemoved, mask, 0.15); // 15% margin

        // Save mask
        string maskPath = masksFolder + "/" + filename + "_mask" + extension;
        imwrite(maskPath, mask);

        // Save CROPPED segmented image
        string segmentedPath = segmentedFolder + "/" + filename + "_seg" + extension;
        imwrite(segmentedPath, segmented); // Save cropped version instead

        string hairPath = hairFolder + "/" + filename + "_seg" + extension;
        imwrite(hairPath, hairRemoved);

        cout << "SUCCESS" << endl;
        processedCount++;
        successCount++;
    }

    cout << "----------------------------------------" << endl;
    cout << "Processing complete!" << endl;
    cout << "Total processed: " << processedCount << endl;
    cout << "Successful: " << successCount << endl;
    cout << "Failed: " << failedCount << endl;

    return 0;
}
