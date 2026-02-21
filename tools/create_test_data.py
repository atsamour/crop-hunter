import cv2
import numpy as np
import os

def create_dummy_data():
    if not os.path.exists("test_images"):
        os.makedirs("test_images")

    # Load existing target image if possible, else create one
    if os.path.exists("test_images/target.jpg"):
        target_img = cv2.imread("test_images/target.jpg")
        print("Loaded existing test_images/target.jpg")
    else:
        # Create a unique "target" image with distinct features
        target_img = np.random.randint(0, 50, (800, 800, 3), dtype=np.uint8) # Dark noise background
        
        # Draw random circles and rectangles with texture
        for i in range(100):
            color = np.random.randint(50, 255, 3).tolist()
            center = np.random.randint(0, 800, 2)
            radius = np.random.randint(10, 100)
            cv2.circle(target_img, tuple(center), radius, color, -1)
            
            # Add some noise inside the shapes
            cv2.randn(target_img[center[1]:center[1]+10, center[0]:center[0]+10], np.array([0,0,0]), np.array([50,50,50]))

        # Save target image
        cv2.imwrite("test_images/target.jpg", target_img)
        print("Created test_images/target.jpg")

    # Create 10 distractor images (random noise)
    for i in range(10):
        noise_img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
        cv2.imwrite(f"test_images/noise_{i}.jpg", noise_img)
    print("Created 10 noise images")

    # Create a "bad quality" thumbnail from the target
    # 1. Crop
    h, w, _ = target_img.shape
    crop_x, crop_y = w // 4, h // 4
    crop_w, crop_h = w // 8, h // 8 # Much smaller crop relative to image
    thumbnail = target_img[crop_y:crop_y+crop_h, crop_x:crop_x+crop_w]
    
    # 2. Resize (downscale) to simulate extreme pixelation
    # Resize to tiny, then scale back up to represent "pixelated" look
    tiny_size = (32, 32)
    thumbnail_tiny = cv2.resize(thumbnail, tiny_size, interpolation=cv2.INTER_LINEAR)
    thumbnail = cv2.resize(thumbnail_tiny, (100, 100), interpolation=cv2.INTER_NEAREST)
    
    # 3. Add Noise (JPEG compression simulation)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 10] # Terrible quality
    _, encimg = cv2.imencode('.jpg', thumbnail, encode_param)
    thumbnail = cv2.imdecode(encimg, 1)

    cv2.imwrite("test_thumbnail.jpg", thumbnail)
    print("Created test_thumbnail.jpg (extreme low quality pixelated crop)")

if __name__ == "__main__":
    create_dummy_data()
