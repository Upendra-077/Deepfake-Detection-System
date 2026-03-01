import os
import cv2
import numpy as np
import tensorflow as tf
from tkinter import messagebox, Tk

# Hide the tiny blank Tkinter window
root = Tk()
root.withdraw()

def fast_detect(image_path):
    # 1. Load Model
    model_path = 'models/deepfake_detector_v1.keras'
    if not os.path.exists(model_path):
        messagebox.showerror("Error", "Model file not found!")
        return

    model = tf.keras.models.load_model(model_path)

    # 2. Load and Prep Image
    img = cv2.imread(image_path)
    if img is None:
        messagebox.showerror("Error", f"Could not load {image_path}")
        return

    # Standardize to what the model expects
    img_resized = cv2.resize(img, (224, 224))
    img_array = img_resized.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # 3. Predict
    prediction = model.predict(img_array, verbose=0)[0][0]
    
    # Class logic
    label = "FAKE" if prediction > 0.5 else "REAL"
    confidence = prediction if prediction > 0.5 else (1 - prediction)
    
    # 4. Show Result in a Pop-up
    result_text = f"Verdict: {label}\nConfidence: {confidence*100:.2f}%"
    messagebox.showinfo("Deepfake Detection Result", result_text)

if __name__ == "__main__":
    fast_detect('real_person.jpg')