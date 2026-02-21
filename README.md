# Image Matcher System

This tool finds which image in a large folder contains a specific cropped/low-quality thumbnail. It is designed to be robust against compression artifacts, noise, and scaling.

## Requirements

- Python 3.7+
- OpenCV (`opencv-python`)
- NumPy

## Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd imgMatcher
    ```

2.  **Create a virtual environment (Recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows use: venv\Scripts\activate
    ```

3.  **Install dependencies:**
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

The script will print progress to the console. If a match is found:
1.  It prints the filename of the matching image.
2.  It saves a visualization named `match_result.jpg` in the current directory, showing the detected region.

## Project Structure

- **`matcher.py`**: The main application script. It scans a folder of images to find one that contains the given thumbnail.
- **`tools/create_test_data.py`**: A utility script to generate synthetic test data. It creates a random "target" image and a set of "noise" images, then generates a low-quality, pixelated thumbnail from the target to verify the matcher's robustness.
- **`tools/debug_match.py`**: A diagnostic tool used to analyze why a specific image/thumbnail pair might fail. It compares different algorithms (ORB, SIFT, AKAZE) and outputs match statistics to help tune the system.

## Tuning

If matches are not found, you can adjust the parameters in `matcher.py`:
- `nfeatures`: Increase to detect more points.
- `fastThreshold`: Lower to detect weaker features (currently set to 0 for maximum sensitivity).
- `ratio_test`: Currently 0.8. Increase to 0.9 for more matches (but more noise), decrease to 0.7 for stricter matching.
