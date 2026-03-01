import cv2
import numpy as np
import os

def generate_images(folder, count, color):
    for i in range(count):
        # Create a 224x224 image with a random solid color/noise
        img = np.full((224, 224, 3), color, dtype=np.uint8)
        # Add some random noise so they aren't identical
        noise = np.random.randint(0, 50, (224, 224, 3), dtype=np.uint8)
        img = cv2.add(img, noise)
        
        file_path = os.path.join(folder, f"img_{i}.jpg")
        cv2.imwrite(file_path, img)

if __name__ == "__main__":
    print("🎨 Generating dummy images for testing...")
    # 'Real' images will be bluish, 'Fake' images will be reddish
    generate_images('data/train/real', 40, [200, 100, 100])
    generate_images('data/train/fake', 40, [100, 100, 200])
    print("✅ Done! 80 images generated across 'real' and 'fake' folders.")