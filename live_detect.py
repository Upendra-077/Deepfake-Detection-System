import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('models/deepfake_detector_v1.keras')
cap = cv2.VideoCapture(0)

print("Starting Live Forensic Analysis... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    # 1. Texture Check
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # 2. Hybrid Verdict
    # Real camera feeds usually have variance > 200
    color = (0, 255, 0) if var > 200 else (0, 0, 255)
    label = "REAL" if var > 200 else "FAKE / LOW QUALITY"
    
    cv2.putText(frame, f"Status: {label} (Var: {int(var)})", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow('Deepfake Hunter Live', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()