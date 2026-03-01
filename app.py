import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# --- CONFIGURATION ---
st.set_page_config(page_title="Deepfake Forensic Shield", page_icon="🛡️")

# Load the model once and cache it to save memory
@st.cache_resource
def load_detection_model():
    return load_model('models/deepfake_detector_v1.keras')

def get_texture_variance(img_array):
    # Convert PIL to OpenCV format
    img_cv = cv2.cvtColor(np.array(img_array), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# --- UI ---
st.title("🛡️ Deepfake Detection Portal")
st.write("Upload a portrait photo to analyze if it is **Authentic** or **AI-Generated**.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display Image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    with st.spinner('Analyzing Pixels and Textures...'):
        model = load_detection_model()
        
        # 1. Prepare for AI Model
        img_resized = image.resize((224, 224))
        img_array = np.expand_dims(np.array(img_resized) / 255.0, axis=0)
        
        # 2. Run AI Score
        nn_score = model.predict(img_array, verbose=0)[0][0]
        
        # 3. Run Texture Variance
        texture_score = get_texture_variance(image)
        
        # --- LOGIC ---
        is_texture_natural = (texture_score > 300)
        
        if is_texture_natural:
            st.success("✅ RESULT: AUTHENTIC (REAL)")
            confidence = min(99.9, (texture_score / 600) * 100)
        else:
            st.error("🚫 RESULT: GENERATED (FAKE)")
            confidence = (1 - nn_score) * 100

        # --- METRICS ---
        col1, col2 = st.columns(2)
        col1.metric("Texture Variance", f"{texture_score:.2f}")
        col2.metric("System Confidence", f"{confidence:.2f}%")
        
        st.info("💡 **Technical Note:** Authentic photos show higher pixel variance due to sensor noise. AI faces are often 'too smooth', resulting in lower variance.")