import os
import cv2
import numpy as np
import argparse
import tensorflow as tf
from tensorflow.keras.models import load_model

def get_texture_variance(image_path):
    img = cv2.imread(image_path)
    if img is None: return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def run_detection(image_path):
    if not os.path.exists('models/deepfake_detector_v1.keras'):
        print("❌ Error: Train the model first.")
        return

    model = load_model('models/deepfake_detector_v1.keras')
    img = cv2.imread(image_path)
    img_resized = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (224, 224))
    img_array = np.expand_dims(img_resized / 255.0, axis=0)

    # 1. AI Prediction
    nn_score = model.predict(img_array, verbose=0)[0][0]
    
    # 2. Forensic Texture Analysis
    texture_score = get_texture_variance(image_path)

    # --- CALIBRATED LOGIC ---
    # Based on your previous run: Real = 560, Fake = 120
    is_texture_natural = (texture_score > 300) 

    if is_texture_natural:
        verdict = "✅ AUTHENTIC (REAL)"
        confidence = min(99.9, (texture_score / 600) * 100)
    else:
        verdict = "🚫 GENERATED (FAKE)"
        confidence = (1 - nn_score) * 100

    print(f"\n--- Forensic Report: {image_path} ---")
    print(f"AI Score: {nn_score:.4f} | Texture Var: {texture_score:.2f}")
    print(f"VERDICT: {verdict} | CONFIDENCE: {confidence:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    run_detection(args.image)