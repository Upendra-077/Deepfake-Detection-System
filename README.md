# 🛡️ Deepfake Forensic Shield
A hybrid Deep Learning and Digital Image Forensics tool to detect AI-generated faces.

## 🚀 Overview
Standard deepfake detectors often overfit to specific facial features. This project implements a **Hybrid Forensic Engine** that combines:
1. **InceptionResNetV2 (CNN):** To identify high-level facial inconsistencies.
2. **Laplacian Variance Analysis:** A forensic technique to detect "unnatural smoothness" or GAN-generated artifacts in pixel textures.

## 🛠️ Features
- **Web Interface:** Upload images via a Streamlit-powered dashboard.
- **Forensic Telemetry:** Real-time calculation of Laplacian Variance.
- **Fine-Tuned Accuracy:** Uses Transfer Learning and Gaussian Noise injection to prevent model memorization.

## 📦 Installation & Usage
1. Clone the repo: `git clone https://github.com/Upendra-077/Deepfake-Detection-System.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the App: `streamlit run app.py`

## 📊 Performance
- **Authentic Photos:** Average Variance ~500+
- **AI-Generated (StyleGAN):** Average Variance ~100-150