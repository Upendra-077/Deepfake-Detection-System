import cv2
import os

def extract_faces_from_video(video_path, output_folder, max_frames=30):
    """
    Extracts faces from a video and saves them as images.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Load the pre-trained Haar Cascade face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    cap = cv2.VideoCapture(video_path)
    count = 0
    frame_id = 0

    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Every 5th frame to avoid near-identical images
        if frame_id % 5 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                # Crop the face
                face_crop = frame[y:y+h, x:x+w]
                # Resize to a standard size for the Neural Network
                face_crop = cv2.resize(face_crop, (224, 224))
                
                face_filename = os.path.join(output_folder, f"frame_{frame_id}.jpg")
                cv2.imwrite(face_filename, face_crop)
                count += 1
                break # Just take the first face found

        frame_id += 1

    cap.release()
    print(f"✅ Extracted {count} faces to {output_folder}")

if __name__ == "__main__":
    # Test it with a dummy path or skip to next step
    print("Utils script ready.")