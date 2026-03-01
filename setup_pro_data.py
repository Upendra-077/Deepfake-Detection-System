import os
import cv2
import shutil

def process_data():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # 1. Reset Folders
    for folder in ['real', 'fake']:
        path = f'data/train/{folder}'
        if os.path.exists(path): shutil.rmtree(path)
        os.makedirs(path)

    # 2. Process REAL face (Your image)
    img = cv2.imread('real_person.jpg')
    if img is not None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face = cv2.resize(img[y:y+h, x:x+w], (224, 224))
            for i in range(100):
                cv2.imwrite(f'data/train/real/sample_{i}.jpg', face)
            print("✅ Processed REAL dataset")

    # 3. Process FAKE faces (Multi-face support)
    fake_files = [f for f in os.listdir('.') if f.startswith('fake') and f.endswith('.jpg')]
    if not fake_files: return
    
    samples_per_fake = 100 // len(fake_files)
    for f_file in fake_files:
        img = cv2.imread(f_file)
        if img is None: continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face = cv2.resize(img[y:y+h, x:x+w], (224, 224))
            for i in range(samples_per_fake):
                cv2.imwrite(f'data/train/fake/{f_file}_{i}.jpg', face)
            print(f"✅ Processed {f_file}")

if __name__ == "__main__":
    process_data()