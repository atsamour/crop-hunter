import cv2
import numpy as np

def analyze_failure(img_path, thumb_path):
    print(f"Analyzing match between {img_path} and {thumb_path}")
    
    # Load images
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    thumb = cv2.imread(thumb_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"Error: Could not load image {img_path}")
        return
    if thumb is None:
        print(f"Error: Could not load thumbnail {thumb_path}")
        return

    print(f"Image Size: {img.shape}")
    print(f"Thumbnail Size: {thumb.shape}")

    # --- Strategy 1: ORB (Current) ---
    print("\n--- Strategy 1: ORB ---")
    orb = cv2.ORB_create(nfeatures=10000, edgeThreshold=5, patchSize=31, fastThreshold=0)
    
    # Upscale thumb if needed (mimicking current logic)
    scale_factor = 1.0
    thumb_proc = thumb.copy()
    if thumb.shape[0] < 200 or thumb.shape[1] < 200:
        scale_factor = 4.0
        thumb_proc = cv2.resize(thumb, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
        print(f"Upscaled thumbnail to {thumb_proc.shape}")

    kp1, des1 = orb.detectAndCompute(thumb_proc, None)
    kp2, des2 = orb.detectAndCompute(img, None)
    
    print(f"Keypoints in Thumb: {len(kp1) if kp1 else 0}")
    print(f"Keypoints in Image: {len(kp2) if kp2 else 0}")

    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        print("Not enough features for matching.")
    else:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)
        
        good = []
        for m, n in matches:
            if m.distance < 0.85 * n.distance:
                good.append(m)
        
        print(f"Good matches (Ratio Test 0.85): {len(good)}")
        
        if len(good) > 4:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if M is not None:
                print(f"Inliers (RANSAC 5.0): {np.sum(mask)}")
            else:
                print("Homography failed.")
        else:
            print("Not enough good matches for Homography.")

    # --- Strategy 2: AKAZE (Alternative) ---
    print("\n--- Strategy 2: AKAZE ---")
    try:
        akaze = cv2.AKAZE_create()
        kp1_a, des1_a = akaze.detectAndCompute(thumb, None) # Use original thumb?
        kp2_a, des2_a = akaze.detectAndCompute(img, None)
        
        print(f"AKAZE Keypoints in Thumb: {len(kp1_a) if kp1_a else 0}")
        print(f"AKAZE Keypoints in Image: {len(kp2_a) if kp2_a else 0}")
        
        if des1_a is not None and des2_a is not None and len(kp1_a) > 2 and len(kp2_a) > 2:
            bf_a = cv2.BFMatcher(cv2.NORM_HAMMING)
            matches_a = bf_a.knnMatch(des1_a, des2_a, k=2)
            
            good_a = []
            for m, n in matches_a:
                if m.distance < 0.8 * n.distance:
                    good_a.append(m)
            
            print(f"AKAZE Good matches: {len(good_a)}")
            
            if len(good_a) > 4:
                src_pts = np.float32([kp1_a[m.queryIdx].pt for m in good_a]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2_a[m.trainIdx].pt for m in good_a]).reshape(-1, 1, 2)
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if M is not None:
                    print(f"AKAZE Inliers: {np.sum(mask)}")
    except Exception as e:
        print(f"AKAZE failed: {e}")

    # --- Strategy 3: SIFT (Patent-free in newer OpenCV) ---
    print("\n--- Strategy 3: SIFT ---")
    try:
        sift = cv2.SIFT_create()
        kp1_s, des1_s = sift.detectAndCompute(thumb, None)
        kp2_s, des2_s = sift.detectAndCompute(img, None)
        
        print(f"SIFT Keypoints in Thumb: {len(kp1_s) if kp1_s else 0}")
        print(f"SIFT Keypoints in Image: {len(kp2_s) if kp2_s else 0}")
        
        if des1_s is not None and des2_s is not None and len(kp1_s) > 2 and len(kp2_s) > 2:
            # SIFT uses L2 Norm, not Hamming
            bf_s = cv2.BFMatcher()
            matches_s = bf_s.knnMatch(des1_s, des2_s, k=2)
            
            good_s = []
            for m, n in matches_s:
                if m.distance < 0.75 * n.distance:
                    good_s.append(m)
            
            print(f"SIFT Good matches: {len(good_s)}")

            if len(good_s) > 4:
                src_pts = np.float32([kp1_s[m.queryIdx].pt for m in good_s]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2_s[m.trainIdx].pt for m in good_s]).reshape(-1, 1, 2)
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if M is not None:
                    print(f"SIFT Inliers: {np.sum(mask)}")

    except Exception as e:
        print(f"SIFT failed (maybe not available): {e}")

if __name__ == "__main__":
    analyze_failure("img_661f24bb.jpg", "thumb3.png")
