import cv2
import numpy as np
import os
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

# Try to import SIFT (available in opencv-python 4.5+)
try:
    # SIFT is now patent-free and included in main build
    feature_detector_create = cv2.SIFT_create
    # SIFT uses L2 norm, not Hamming
    matcher_norm = cv2.NORM_L2
    # print("Using SIFT feature detector (Robust).")
except AttributeError:
    # print("SIFT not available, falling back to ORB (Fast).")
    feature_detector_create = cv2.ORB_create
    matcher_norm = cv2.NORM_HAMMING

def process_image(image_path, thumbnail_pts, thumbnail_des):
    """
    Worker function to process a single image.
    Tries multiple scales to find the best match.
    """
    try:
        # Load image in grayscale
        img_scene_original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img_scene_original is None:
            return image_path, 0, None, None

        best_inliers = 0
        best_H = None
        best_dims = None

        # Multi-scale approach: match against original, 50%, and 25% scale
        # This helps when the thumbnail is very low resolution/pixelated compared to the scene
        scales = [1.0, 0.5, 0.25]
        
        for scale in scales:
            if scale == 1.0:
                img_scene = img_scene_original
            else:
                new_width = int(img_scene_original.shape[1] * scale)
                new_height = int(img_scene_original.shape[0] * scale)
                img_scene = cv2.resize(img_scene_original, (new_width, new_height))

            # Detect features in the scene image at this scale
            # SIFT doesn't take same params as ORB
            if matcher_norm == cv2.NORM_L2: # SIFT
                detector = feature_detector_create()
            else: # ORB
                detector = feature_detector_create(nfeatures=5000, edgeThreshold=5, patchSize=31, fastThreshold=0)
                
            kp_scene, des_scene = detector.detectAndCompute(img_scene, None)

            if des_scene is None or len(kp_scene) < 2:
                continue

            # Match features
            if matcher_norm == cv2.NORM_L2:
                # KD-Tree is faster for SIFT
                flann_params = dict(algorithm=1, trees=5)
                search_params = dict(checks=50)
                bf = cv2.FlannBasedMatcher(flann_params, search_params)
            else:
                bf = cv2.BFMatcher(matcher_norm, crossCheck=False)
                
            try:
                matches = bf.knnMatch(thumbnail_des, des_scene, k=2)
            except cv2.error:
                continue

            # Apply Lowe's Ratio Test
            good_matches = []
            ratio_thresh = 0.75 if matcher_norm == cv2.NORM_L2 else 0.85
            for m, n in matches:
                if m.distance < ratio_thresh * n.distance:
                    good_matches.append(m)

            # Geometric Verification with RANSAC
            if len(good_matches) > 6: # Lowered threshold due to pixelation difficulty
                src_pts = np.float32([thumbnail_pts[m.queryIdx] for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_scene[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

                # Find homography
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                
                if M is not None:
                    matches_mask = mask.ravel().tolist()
                    num_inliers = np.sum(matches_mask)
                    
                    if num_inliers > best_inliers:
                        best_inliers = num_inliers
                        # Scale the Homography matrix back to original image coordinates
                        if scale != 1.0:
                            M_final = M.copy()
                            M_final[0, :] /= scale
                            M_final[1, :] /= scale
                            M_final[2, 0:2] /= scale # Perspective terms? 
                            # Wait, Homography scaling is tricky. 
                            # Let's recompute it on original points? No.
                            # Just scaling the translation part (0,2) and (1,2) is enough for Affine, 
                            # but for Homography it's H_orig = Scale_inv * H_scaled * Scale ?
                            # H_scaled maps x_src -> x_scaled
                            # x_scaled = Scale * x_orig
                            # Scale * x_orig = H_scaled * x_src
                            # x_orig = Scale_inv * H_scaled * x_src
                            # So H_orig = Scale_inv * H_scaled
                            inv_scale = 1.0 / scale
                            scale_mat_inv = np.diag([inv_scale, inv_scale, 1])
                            best_H = np.dot(scale_mat_inv, M)
                        else:
                            best_H = M
                        best_dims = (img_scene_original.shape[1], img_scene_original.shape[0])

        return image_path, best_inliers, best_H, best_dims

    except Exception as e:
        # print(f"Error processing {image_path}: {e}")
        return image_path, 0, None, None

def find_thumbnail_in_folder(folder_path, thumbnail_path):
    # 1. Load Thumbnail
    img_template = cv2.imread(thumbnail_path, cv2.IMREAD_GRAYSCALE)
    if img_template is None:
        print(f"Error: Could not load thumbnail at {thumbnail_path}")
        return
    
    print(f"Thumbnail loaded: {img_template.shape}")

    # Upscale thumbnail if it's too small or pixelated to help feature detection
    scale_factor = 1.0
    if img_template.shape[0] < 200 or img_template.shape[1] < 200:
        print("Upscaling small/pixelated thumbnail for better feature extraction...")
        scale_factor = 4.0
        img_template = cv2.resize(img_template, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)

    # 2. Extract Features from Thumbnail
    if matcher_norm == cv2.NORM_L2: # SIFT
        detector = feature_detector_create()
    else: # ORB
        detector = feature_detector_create(nfeatures=10000, edgeThreshold=5, patchSize=31, fastThreshold=0)
        
    kp_template, des_template = detector.detectAndCompute(img_template, None)

    if des_template is None or len(kp_template) < 5:
        print(f"Error: Not enough features from thumbnail. Found {len(kp_template) if kp_template else 0}")
        return
    
    print(f"Thumbnail features extracted: {len(kp_template)}")
    
    # Convert KeyPoints to numpy array of points for pickling/processing
    thumbnail_pts = np.array([kp.pt for kp in kp_template], dtype=np.float32)

    # 3. List all images in the folder
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    image_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(valid_extensions):
                image_files.append(os.path.join(root, file))
    
    total_images = len(image_files)
    print(f"Found {total_images} images to scan.")

    if total_images == 0:
        return

    # 4. Parallel Processing
    best_match_file = None
    max_inliers = 0
    best_homography = None
    best_dims = None

    print(f"Scanning images with {multiprocessing.cpu_count()} cores...")

    # Use ProcessPoolExecutor
    with ProcessPoolExecutor() as executor:
        # Submit tasks passing the numpy array of points instead of KeyPoint objects
        futures = {executor.submit(process_image, img_path, thumbnail_pts, des_template): img_path for img_path in image_files}
        
        for i, future in enumerate(as_completed(futures)):
            try:
                result = future.result()
                if result:
                    img_path, num_inliers, H, dims = result
                    
                    if num_inliers > max_inliers:
                        max_inliers = num_inliers
                        best_match_file = img_path
                        best_homography = H
                        best_dims = dims
                        print(f"New best match: {os.path.basename(img_path)} with {num_inliers} inliers")
            except Exception as e:
                print(f"Worker exception: {e}")

            # Simple progress indicator
            if i % 100 == 0 and i > 0:
                print(f"Processed {i}/{total_images} images...")

    # 5. Output Results
    if best_match_file and max_inliers > 8: # Threshold (slightly lowered)
        print("\n" + "="*40)
        print(f"MATCH FOUND: {best_match_file}")
        print(f"Confidence (Inliers): {max_inliers}")
        print("="*40)
        
        # Adjust Homography if we scaled the thumbnail
        if scale_factor != 1.0:
            # H currently maps (upscaled_thumb) -> (scene)
            # We want (original_thumb) -> (scene)
            # original * scale = upscaled
            # T_scale = [[s, 0, 0], [0, s, 0], [0, 0, 1]]
            # H_final = H_current * T_scale
            scale_matrix = np.array([[scale_factor, 0, 0], [0, scale_factor, 0], [0, 0, 1]])
            best_homography = np.dot(best_homography, scale_matrix)

        # Optional: Visualize
        visualize_match(thumbnail_path, best_match_file, best_homography)
    else:
        print("\nNo matching image found.")

def visualize_match(thumbnail_path, match_path, H):
    img1 = cv2.imread(thumbnail_path)
    img2 = cv2.imread(match_path)
    
    if img1 is None or img2 is None:
        return

    h, w, d = img1.shape
    pts = np.float32([[0,0],[0,h-1],[w-1,h-1],[w-1,0]]).reshape(-1,1,2)
    
    # Project corners into scene
    dst = cv2.perspectiveTransform(pts, H)
    
    # Draw bounding box
    img2 = cv2.polylines(img2, [np.int32(dst)], True, (0, 255, 0), 3, cv2.LINE_AA)
    
    output_filename = "match_result.jpg"
    cv2.imwrite(output_filename, img2)
    print(f"Visualization saved to {output_filename}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 matcher.py <images_folder> <thumbnail_path>")
        sys.exit(1)
    
    folder = sys.argv[1]
    thumb = sys.argv[2]
    
    find_thumbnail_in_folder(folder, thumb)
