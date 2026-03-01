import cv2
import os

def prepare_real_face(image_path):
    # Create the training directory if it doesn't exist
    output_dir = 'data/train/real'
    os.makedirs(output_dir, exist_ok=True)

    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Error: Could not find {image_path}")
        return

    # Use Haar Cascade to find the face
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) == 0:
        print("❌ No face detected. Try a clearer photo!")
        return

    # Crop and save the first face found
    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]
        face = cv2.resize(face, (224, 224))
        
        # Save 20 copies with slight variations to 'boost' our dataset
        for i in range(20):
            cv2.imwrite(os.path.join(output_dir, f"my_face_{i}.jpg"), face)
        
        print(f"✅ Extracted face and saved 20 copies to {output_dir}")
        break

if __name__ == "__main__":
    prepare_real_face('real_person.jpg')