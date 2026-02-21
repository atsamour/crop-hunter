# Image Matcher System

This tool finds which image in a large folder contains a specific cropped/low-quality thumbnail. It is designed to be robust against compression artifacts, noise, and scaling.

## Requirements

- Python 3.7+
- OpenCV (`opencv-python`)
- NumPy

## Installation

```bash
pip install opencv-python numpy
```

## Usage

Run the `matcher.py` script with the path to your image folder and the thumbnail file:

```bash
python matcher.py <folder_of_images> <thumbnail_path>
```

**Example:**
```bash
python matcher.py ./my_vacation_photos ./mystery_crop.jpg
```

## How It Works

1.  **Adaptive Preprocessing:** 
    - Checks if the thumbnail is small or pixelated.
    - If so, it significantly upscales it (bicubic interpolation) to recover "blob" features from pixel blocks.
2.  **Robust Feature Extraction (SIFT):** 
    - Uses **SIFT (Scale-Invariant Feature Transform)** instead of ORB.
    - SIFT is much more resilient to blurring, noise, rotation, and significant scale differences than ORB.
    - It extracts "blob-like" features that survive compression artifacts better than ORB's "corner-like" features.
3.  **Multi-Scale Scanning:** 
    - Scans every image in the folder.
    - Matches features against the original scene size, as well as 50% and 25% downscaled versions. This handles cases where the thumbnail is a tiny crop of a huge image.
4.  **Matching:** Compares features using a FLANN-based Matcher (for speed with SIFT descriptors).
5.  **Verification:** 
    - Applies Lowe's Ratio Test to filter weak matches.
    - Uses **RANSAC Homography** to verify geometric consistency.
6.  **Result:** Outputs the best match and a visualization.

## Note on Performance
Because SIFT is computationally heavier than ORB, scanning thousands of images might take longer (e.g., 20-30 minutes for 5000 images depending on resolution and CPU). However, the accuracy for "bad quality" thumbnails is significantly higher. The script uses all available CPU cores to speed this up.

## Project Structure

- **`matcher.py`**: The main application script. It scans a folder of images to find one that contains the given thumbnail.
- **`create_test_data.py`**: A utility script to generate synthetic test data. It creates a random "target" image and a set of "noise" images, then generates a low-quality, pixelated thumbnail from the target to verify the matcher's robustness.
- **`debug_match.py`**: A diagnostic tool used to analyze why a specific image/thumbnail pair might fail. It compares different algorithms (ORB, SIFT, AKAZE) and outputs match statistics to help tune the system.

## Tuning

If matches are not found, you can adjust the parameters in `matcher.py`:
- `nfeatures`: Increase to detect more points.
- `fastThreshold`: Lower to detect weaker features (currently set to 0 for maximum sensitivity).
- `ratio_test`: Currently 0.8. Increase to 0.9 for more matches (but more noise), decrease to 0.7 for stricter matching.
