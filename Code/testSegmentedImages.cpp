#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <vector>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <ctime>

namespace fs = std::filesystem;

// ============================================================================
// CONFIGURATION
// ============================================================================

struct CheckerConfig {
    std::string dataFolder = "Data";
    std::string segmentedFolder = R"segmented_images";
    std::string checkedFolder = R"segmented_images_checked";
    std::string progressFile = "checking_progress_benign.txt";
    std::string statsFile = "checking_stats_benign.txt";
    
    int windowWidth = 1920;
    int windowHeight = 1080;
    int displayHeight = 900;  // Height for image display
    
    bool showDifference = true;  // Show difference visualization
    bool autoSave = true;        // Auto-save progress periodically
};

// ============================================================================
// IMAGE PAIR STRUCTURE
// ============================================================================

struct ImagePair {
    std::string originalPath;
    std::string segmentedPath;
    std::string filename;
    bool checked = false;
    bool approved = false;
};

// ============================================================================
// SESSION STATISTICS
// ============================================================================

struct SessionStats {
    int totalImages = 0;
    int checkedImages = 0;
    int approvedImages = 0;
    int rejectedImages = 0;
    int remainingImages = 0;
    
    std::chrono::system_clock::time_point startTime;
    std::chrono::system_clock::time_point endTime;
    
    void start() {
        startTime = std::chrono::system_clock::now();
    }
    
    void update(int total, int checked, int approved) {
        totalImages = total;
        checkedImages = checked;
        approvedImages = approved;
        rejectedImages = checked - approved;
        remainingImages = total - checked;
    }
    
    double getElapsedMinutes() const {
        auto now = std::chrono::system_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::minutes>(now - startTime);
        return duration.count();
    }
    
    double getAverageTimePerImage() const {
        if (checkedImages == 0) return 0.0;
        return getElapsedMinutes() / checkedImages;
    }
    
    double getEstimatedTimeRemaining() const {
        return getAverageTimePerImage() * remainingImages;
    }
    
    std::string getFormattedStats() const {
        std::stringstream ss;
        ss << "=== SESSION STATISTICS ===\n";
        ss << "Total images: " << totalImages << "\n";
        ss << "Checked: " << checkedImages << " (" 
           << (totalImages > 0 ? (checkedImages * 100.0 / totalImages) : 0) << "%)\n";
        ss << "Approved: " << approvedImages << "\n";
        ss << "Rejected: " << rejectedImages << "\n";
        ss << "Remaining: " << remainingImages << "\n";
        ss << "Elapsed time: " << getElapsedMinutes() << " minutes\n";
        ss << "Avg time/image: " << getAverageTimePerImage() << " minutes\n";
        ss << "Est. remaining: " << getEstimatedTimeRemaining() << " minutes\n";
        return ss.str();
    }
};

// ============================================================================
// MAIN CHECKER CLASS
// ============================================================================

class SegmentationChecker {
private:
    CheckerConfig config;
    std::vector<ImagePair> imagePairs;
    int currentIndex;
    SessionStats stats;
    
    cv::Mat displayImage;
    bool running;
    
    // Mouse callback data
    struct MouseData {
        bool yesButtonHovered = false;
        bool noButtonHovered = false;
        bool backButtonHovered = false;
        bool statsButtonHovered = false;
        cv::Rect yesButton;
        cv::Rect noButton;
        cv::Rect backButton;
        cv::Rect statsButton;
    } mouseData;
    
public:
    SegmentationChecker(const CheckerConfig& cfg) : config(cfg), currentIndex(0), running(true) {
        // Create output directory
        fs::create_directories(config.checkedFolder);
    }
    
    // ========================================================================
    // INITIALIZATION
    // ========================================================================
    
    bool loadImagePairs() {
        std::cout << "Loading image pairs..." << std::endl;
        
        // Get all files in Data folder
        std::vector<std::string> originalFiles;
        
        for (const auto& entry : fs::directory_iterator(config.dataFolder)) {
            if (entry.is_regular_file()) {
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                    originalFiles.push_back(entry.path().filename().string());
                }
            }
        }
        
        std::cout << "Found " << originalFiles.size() << " original images" << std::endl;
        
        // Match with segmented files
        int foundPairs = 0;
        for (const auto& origFile : originalFiles) {
            // Construct segmented filename
            fs::path origPath(origFile);
            std::string stem = origPath.stem().string();
            std::string ext = origPath.extension().string();
            std::string segmentedFile = stem + "_seg" + ext;
            
            fs::path segPath = fs::path(config.segmentedFolder) / segmentedFile;
            
            if (fs::exists(segPath)) {
                ImagePair pair;
                pair.originalPath = (fs::path(config.dataFolder) / origFile).string();
                pair.segmentedPath = segPath.string();
                pair.filename = origFile;
                
                imagePairs.push_back(pair);
                foundPairs++;
            }
        }
        
        std::cout << "Found " << foundPairs << " matching pairs" << std::endl;
        
        if (imagePairs.empty()) {
            std::cerr << "ERROR: No image pairs found!" << std::endl;
            return false;
        }
        
        // Sort by filename for consistent ordering
        std::sort(imagePairs.begin(), imagePairs.end(), 
                  [](const ImagePair& a, const ImagePair& b) {
                      return a.filename < b.filename;
                  });
        
        // Load progress if exists
        loadProgress();
        
        stats.update(imagePairs.size(), getCheckedCount(), getApprovedCount());
        
        return true;
    }
    
    // ========================================================================
    // PROGRESS MANAGEMENT
    // ========================================================================
    
    void loadProgress() {
        if (!fs::exists(config.progressFile)) {
            std::cout << "No previous progress found, starting fresh" << std::endl;
            return;
        }
        
        std::ifstream file(config.progressFile);
        std::string line;
        
        int loaded = 0;
        while (std::getline(file, line)) {
            if (line.empty()) continue;
            
            // Format: filename,checked,approved
            size_t comma1 = line.find(',');
            size_t comma2 = line.find(',', comma1 + 1);
            
            if (comma1 == std::string::npos || comma2 == std::string::npos) continue;
            
            std::string filename = line.substr(0, comma1);
            bool checked = (line.substr(comma1 + 1, comma2 - comma1 - 1) == "1");
            bool approved = (line.substr(comma2 + 1) == "1");
            
            // Find matching pair
            for (auto& pair : imagePairs) {
                if (pair.filename == filename) {
                    pair.checked = checked;
                    pair.approved = approved;
                    loaded++;
                    break;
                }
            }
        }
        
        std::cout << "Loaded progress for " << loaded << " images" << std::endl;
        
        // Find first unchecked image
        for (size_t i = 0; i < imagePairs.size(); i++) {
            if (!imagePairs[i].checked) {
                currentIndex = i;
                break;
            }
        }
    }
    
    void saveProgress() {
        std::ofstream file(config.progressFile);
        
        for (const auto& pair : imagePairs) {
            file << pair.filename << "," 
                 << (pair.checked ? "1" : "0") << ","
                 << (pair.approved ? "1" : "0") << "\n";
        }
        
        std::cout << "Progress saved" << std::endl;
    }
    
    void saveStats() {
        std::ofstream file(config.statsFile);
        file << stats.getFormattedStats();
    }
    
    // ========================================================================
    // IMAGE DISPLAY
    // ========================================================================
    
    cv::Mat createDisplayImage(int index) {
    if (index < 0 || index >= imagePairs.size()) {
        return cv::Mat::zeros(config.displayHeight, config.windowWidth, CV_8UC3);
    }
    
    const auto& pair = imagePairs[index];
    
    // Load images
    cv::Mat original = cv::imread(pair.originalPath);
    cv::Mat segmented = cv::imread(pair.segmentedPath);
    
    if (original.empty() || segmented.empty()) {
        std::cerr << "ERROR: Could not load images for " << pair.filename << std::endl;
        return cv::Mat::zeros(config.displayHeight, config.windowWidth, CV_8UC3);
    }
    
    // Show in separate windows
    cv::namedWindow("Original", cv::WINDOW_NORMAL);
    cv::namedWindow("Segmented", cv::WINDOW_NORMAL);
    
    cv::imshow("Original", original);
    cv::imshow("Segmented", segmented);
    
    // Create UI display only
    cv::Mat display = cv::Mat(config.displayHeight, config.windowWidth, CV_8UC3, 
                             cv::Scalar(40, 40, 40));
    
    // Draw UI
    drawUI(display, index);
    
    return display;
}
    
    void drawUI(cv::Mat& display, int index) {
        int uiTop = config.displayHeight - 180;
        
        // Background for UI
        cv::rectangle(display, cv::Point(0, uiTop), 
                     cv::Point(config.windowWidth, config.displayHeight),
                     cv::Scalar(30, 30, 30), -1);
        
        // File info
        std::string filename = imagePairs[index].filename;
        std::string fileInfo = "File: " + filename + " [" + 
                              std::to_string(index + 1) + "/" + 
                              std::to_string(imagePairs.size()) + "]";
        
        cv::putText(display, fileInfo, cv::Point(20, uiTop + 30),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
        
        // Progress bar
        int barWidth = config.windowWidth - 40;
        int barHeight = 30;
        int barX = 20;
        int barY = uiTop + 50;
        
        // Progress bar background
        cv::rectangle(display, cv::Point(barX, barY), 
                     cv::Point(barX + barWidth, barY + barHeight),
                     cv::Scalar(60, 60, 60), -1);
        
        // Progress bar fill
        int checkedCount = getCheckedCount();
        double progress = (double)checkedCount / imagePairs.size();
        int fillWidth = (int)(barWidth * progress);
        
        cv::rectangle(display, cv::Point(barX, barY), 
                     cv::Point(barX + fillWidth, barY + barHeight),
                     cv::Scalar(0, 200, 0), -1);
        
        // Progress text
        std::string progressText = std::to_string(checkedCount) + " / " + 
                                  std::to_string(imagePairs.size()) + " checked (" +
                                  std::to_string((int)(progress * 100)) + "%)";
        
        cv::putText(display, progressText, 
                   cv::Point(barX + barWidth / 2 - 100, barY + 22),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
        
        // Buttons
        int buttonY = uiTop + 100;
        int buttonWidth = 200;
        int buttonHeight = 60;
        int buttonSpacing = 30;
        
        int centerX = config.windowWidth / 2;
        
        // YES button
        mouseData.yesButton = cv::Rect(centerX - buttonWidth - buttonSpacing/2, buttonY, 
                                       buttonWidth, buttonHeight);
        cv::Scalar yesColor = mouseData.yesButtonHovered ? 
                             cv::Scalar(0, 255, 0) : cv::Scalar(0, 180, 0);
        cv::rectangle(display, mouseData.yesButton, yesColor, -1);
        cv::rectangle(display, mouseData.yesButton, cv::Scalar(255, 255, 255), 2);
        cv::putText(display, "YES (Y)", 
                   cv::Point(mouseData.yesButton.x + 40, mouseData.yesButton.y + 40),
                   cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 2);
        
        // NO button
        mouseData.noButton = cv::Rect(centerX + buttonSpacing/2, buttonY, 
                                      buttonWidth, buttonHeight);
        cv::Scalar noColor = mouseData.noButtonHovered ? 
                            cv::Scalar(0, 0, 255) : cv::Scalar(0, 0, 180);
        cv::rectangle(display, mouseData.noButton, noColor, -1);
        cv::rectangle(display, mouseData.noButton, cv::Scalar(255, 255, 255), 2);
        cv::putText(display, "NO (N)", 
                   cv::Point(mouseData.noButton.x + 50, mouseData.noButton.y + 40),
                   cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 2);
        
        // BACK button (left side)
        mouseData.backButton = cv::Rect(20, buttonY, 150, buttonHeight);
        cv::Scalar backColor = mouseData.backButtonHovered ? 
                              cv::Scalar(200, 200, 0) : cv::Scalar(100, 100, 0);
        cv::rectangle(display, mouseData.backButton, backColor, -1);
        cv::rectangle(display, mouseData.backButton, cv::Scalar(255, 255, 255), 2);
        cv::putText(display, "BACK (B)", 
                   cv::Point(mouseData.backButton.x + 15, mouseData.backButton.y + 40),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
        
        // STATS button (right side)
        mouseData.statsButton = cv::Rect(config.windowWidth - 170, buttonY, 150, buttonHeight);
        cv::Scalar statsColor = mouseData.statsButtonHovered ? 
                               cv::Scalar(200, 100, 200) : cv::Scalar(100, 50, 100);
        cv::rectangle(display, mouseData.statsButton, statsColor, -1);
        cv::rectangle(display, mouseData.statsButton, cv::Scalar(255, 255, 255), 2);
        cv::putText(display, "STATS (S)", 
                   cv::Point(mouseData.statsButton.x + 10, mouseData.statsButton.y + 40),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
        
        // Instructions
        std::string instructions = "Keyboard: Y=Yes | N=No | B=Back | S=Stats | Q=Quit & Save";
        cv::putText(display, instructions, cv::Point(20, config.displayHeight - 10),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
    }
    
    // ========================================================================
    // USER INTERACTION
    // ========================================================================
    
    static void mouseCallback(int event, int x, int y, int flags, void* userdata) {
        SegmentationChecker* checker = static_cast<SegmentationChecker*>(userdata);
        
        if (event == cv::EVENT_MOUSEMOVE) {
            // Update hover states
            checker->mouseData.yesButtonHovered = checker->mouseData.yesButton.contains(cv::Point(x, y));
            checker->mouseData.noButtonHovered = checker->mouseData.noButton.contains(cv::Point(x, y));
            checker->mouseData.backButtonHovered = checker->mouseData.backButton.contains(cv::Point(x, y));
            checker->mouseData.statsButtonHovered = checker->mouseData.statsButton.contains(cv::Point(x, y));
        }
        else if (event == cv::EVENT_LBUTTONDOWN) {
            if (checker->mouseData.yesButton.contains(cv::Point(x, y))) {
                checker->approveImage();
            }
            else if (checker->mouseData.noButton.contains(cv::Point(x, y))) {
                checker->rejectImage();
            }
            else if (checker->mouseData.backButton.contains(cv::Point(x, y))) {
                checker->goBack();
            }
            else if (checker->mouseData.statsButton.contains(cv::Point(x, y))) {
                checker->showStats();
            }
        }
    }
    
    void approveImage() {
        if (currentIndex >= imagePairs.size()) return;
        
        auto& pair = imagePairs[currentIndex];
        
        // Copy to checked folder
        fs::path sourcePath(pair.segmentedPath);
        fs::path destPath = fs::path(config.checkedFolder) / sourcePath.filename();
        
        try {
            fs::copy_file(sourcePath, destPath, fs::copy_options::overwrite_existing);
            
            pair.checked = true;
            pair.approved = true;
            
            std::cout << "✓ APPROVED: " << pair.filename << std::endl;
            
            // Move to next image
            currentIndex++;
            
            // Update stats
            stats.update(imagePairs.size(), getCheckedCount(), getApprovedCount());
            
            // Auto-save every 10 images
            if (getCheckedCount() % 10 == 0) {
                saveProgress();
            }
            
        } catch (const fs::filesystem_error& e) {
            std::cerr << "ERROR copying file: " << e.what() << std::endl;
        }
    }
    
    void rejectImage() {
        if (currentIndex >= imagePairs.size()) return;
        
        auto& pair = imagePairs[currentIndex];
        pair.checked = true;
        pair.approved = false;
        
        std::cout << "✗ REJECTED: " << pair.filename << std::endl;
        
        // Move to next image
        currentIndex++;
        
        // Update stats
        stats.update(imagePairs.size(), getCheckedCount(), getApprovedCount());
        
        // Auto-save every 10 images
        if (getCheckedCount() % 10 == 0) {
            saveProgress();
        }
    }
    
    void goBack() {
        if (currentIndex > 0) {
            currentIndex--;
            
            // Uncheck the previous image
            auto& pair = imagePairs[currentIndex];
            
            // If it was approved, remove from checked folder
            if (pair.approved) {
                fs::path sourcePath(pair.segmentedPath);
                fs::path destPath = fs::path(config.checkedFolder) / sourcePath.filename();
                
                try {
                    if (fs::exists(destPath)) {
                        fs::remove(destPath);
                    }
                } catch (const fs::filesystem_error& e) {
                    std::cerr << "ERROR removing file: " << e.what() << std::endl;
                }
            }
            
            pair.checked = false;
            pair.approved = false;
            
            std::cout << "← Going back to: " << pair.filename << std::endl;
            
            stats.update(imagePairs.size(), getCheckedCount(), getApprovedCount());
        }
    }
    
    void showStats() {
        std::cout << "\n" << stats.getFormattedStats() << std::endl;
        
        // Create stats popup window
        cv::Mat statsDisplay = cv::Mat(600, 500, CV_8UC3, cv::Scalar(40, 40, 40));
        
        std::vector<std::string> lines;
        std::stringstream ss(stats.getFormattedStats());
        std::string line;
        while (std::getline(ss, line)) {
            lines.push_back(line);
        }
        
        int y = 50;
        for (const auto& line : lines) {
            cv::putText(statsDisplay, line, cv::Point(20, y),
                       cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
            y += 40;
        }
        
        cv::putText(statsDisplay, "Press any key to continue", cv::Point(100, 550),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 200), 1);
        
        cv::imshow("Statistics", statsDisplay);
        cv::waitKey(0);
        cv::destroyWindow("Statistics");
    }
    
    // ========================================================================
    // HELPERS
    // ========================================================================
    
    int getCheckedCount() const {
        return std::count_if(imagePairs.begin(), imagePairs.end(),
                           [](const ImagePair& p) { return p.checked; });
    }
    
    int getApprovedCount() const {
        return std::count_if(imagePairs.begin(), imagePairs.end(),
                           [](const ImagePair& p) { return p.approved; });
    }
    
    // ========================================================================
    // MAIN RUN LOOP
    // ========================================================================
    
    void run() {
        stats.start();
        
        cv::namedWindow("Segmentation Checker", cv::WINDOW_NORMAL);
        cv::resizeWindow("Segmentation Checker", config.windowWidth, config.displayHeight);
        cv::setMouseCallback("Segmentation Checker", mouseCallback, this);
        
        std::cout << "\n=== SEGMENTATION CHECKER ===" << std::endl;
        std::cout << "Total images to check: " << imagePairs.size() << std::endl;
        std::cout << "Already checked: " << getCheckedCount() << std::endl;
        std::cout << "Starting at image: " << (currentIndex + 1) << std::endl;
        std::cout << "\nControls:" << std::endl;
        std::cout << "  Y or Click YES = Approve and copy to " << config.checkedFolder << std::endl;
        std::cout << "  N or Click NO  = Reject (move to next)" << std::endl;
        std::cout << "  B or Click BACK = Go back to previous image" << std::endl;
        std::cout << "  S or Click STATS = Show statistics" << std::endl;
        std::cout << "  Q = Quit and save progress" << std::endl;
        std::cout << "\nPress any key to start..." << std::endl;
        
        cv::waitKey(0);
        
        while (running && currentIndex < imagePairs.size()) {
            // Create and display current image
            displayImage = createDisplayImage(currentIndex);
            cv::imshow("Segmentation Checker", displayImage);
            
            // Wait for key press
            int key = cv::waitKey(1);
            
            if (key == 'y' || key == 'Y') {
                approveImage();
            }
            else if (key == 'n' || key == 'N') {
                rejectImage();
            }
            else if (key == 'b' || key == 'B') {
                goBack();
            }
            else if (key == 's' || key == 'S') {
                showStats();
            }
            else if (key == 'q' || key == 'Q' || key == 27) {  // ESC
                running = false;
            }
        }
        
        // Final save and stats
        saveProgress();
        saveStats();
        
        std::cout << "\n=== SESSION COMPLETE ===" << std::endl;
        std::cout << stats.getFormattedStats() << std::endl;
        std::cout << "\nProgress saved to: " << config.progressFile << std::endl;
        std::cout << "Approved images copied to: " << config.checkedFolder << std::endl;
        
        cv::destroyAllWindows();
    }
};

// ============================================================================
// MAIN
// ============================================================================

int main(int argc, char** argv) {
    CheckerConfig config;
    
    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) {
            config.dataFolder = argv[++i];
        }
        else if (arg == "--segmented" && i + 1 < argc) {
            config.segmentedFolder = argv[++i];
        }
        else if (arg == "--checked" && i + 1 < argc) {
            config.checkedFolder = argv[++i];
        }
        else if (arg == "--help") {
            std::cout << "Usage: " << argv[0] << " [options]\n";
            std::cout << "Options:\n";
            std::cout << "  --data <folder>       Original images folder (default: Data)\n";
            std::cout << "  --segmented <folder>  Segmented images folder (default: Segmented)\n";
            std::cout << "  --checked <folder>    Output folder (default: SegmentedChecked)\n";
            std::cout << "  --help                Show this help\n";
            return 0;
        }
    }
    
    SegmentationChecker checker(config);
    
    if (!checker.loadImagePairs()) {
        std::cerr << "Failed to load image pairs" << std::endl;
        return 1;
    }
    
    checker.run();
    
    return 0;
}