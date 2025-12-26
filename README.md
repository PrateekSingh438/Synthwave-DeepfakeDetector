# Synthwave-DeepfakeDetecto
 # 🧠 Deepfake Detection with Explainable ML (Grad-CAM)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0%2B-orange)
![Deep Learning](https://img.shields.io/badge/Model-CNN%20%7C%20EfficientNetB0-red)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![License](https://img.shields.io/badge/License-MIT-green)

> **A Full-Stack solution to detect deepfakes and visualize the "Why" behind the model's decision.**

---

## 📸 Project Overview

This project implements a comprehensive **Deepfake Image Detection System** that bridges the gap between high-performance Deep Learning and human interpretability.

The core of the system is a **Convolutional Neural Network (CNN)** built upon the **EfficientNetB0** architecture. EfficientNetB0 was chosen for its balance of accuracy and computational efficiency, making it ideal for rapid inference.

Crucially, the project integrates **Grad-CAM (Gradient-weighted Class Activation Mapping)** to overlay heatmaps on the image, revealing exactly which pixel regions the CNN focused on to classify the image as **Real** or **Deepfake**.

### ✨ Key Features
- **🛡️ Advanced CNN Architecture:** Utilizes **EfficientNetB0** (Transfer Learning) for robust feature extraction and binary classification.
- **👁️ Explainable Machine Learning:** Generates transparent heatmaps to validate model focus (e.g., identifying artifacts in eyes/mouth vs. background noise).
- **💻 Modern Web Interface:** A sleek React-based UI with drag-and-drop functionality and live previews.
- **⚡ Real-time Feedback:** Instant confidence scores and visual overlays.

---

## 🖼️ Screenshots

| Upload Interface | Prediction & Heatmap |
|:----------------:|:--------------------:|
| ![Interface](https://via.placeholder.com/400x200?text=Upload+Screen) | ![Result](https://via.placeholder.com/400x200?text=Grad-CAM+Result) |

---

## 🛠️ Tech Stack

### **Backend (Model & API)**
* **Core:** Python
* **Framework:** Flask
* **Deep Learning:** TensorFlow / Keras
* **Model Architecture:** EfficientNetB0 (CNN)
* **Image Processing:** OpenCV, NumPy
* **Interpretability:** Grad-CAM

### **Frontend (User Interface)**
* **Framework:** React.js
* **Styling:** CSS3, Custom UI components
* **Libraries:** `react-dropzone` for file handling, `axios` for API requests

---

## 📂 Project Structure

```bash
project-root/
│
├── backend/                  # Flask Server & Logic
│   ├── model/                # Pre-trained models
│   │   ├── final_efficientnet_model.keras  # The trained EfficientNetB0 model
│   │   └── class_indices.json
│   ├── uploads/              # Temp storage for processing
│   ├── app.py                # Main application entry point
│   ├── gradcam.py            # Gradient visualization logic
│   └── requirements.txt      # Python dependencies
│
├── frontend/                 # React Client
│   ├── public/
│   ├── src/
│   │   ├── components/       # UI Components
│   │   ├── App.js            # Main React logic
│   │   └── api.js            # Axios configuration
│   └── package.json          # Node dependencies
│
└── README.md


Installation & Run
1. Backend Setup
Navigate to the backend directory, install dependencies, and start the server.
cd backend

# Create a virtual environment (Optional but recommended)
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the Flask App
python app.py


2. Frontend Setup
Open a new terminal, navigate to the frontend directory, and start the React app.

cd frontend

# Install Node modules
npm install

# Start the development server
npm start


Understanding Grad-CAM Heatmaps
This project uses Grad-CAM to make the "Black Box" of the CNN transparent.

🔴 Red/Yellow Areas: High importance. The EfficientNetB0 model relied heavily on these pixels to make its decision.

🔵 Blue/Dark Areas: Low importance. These areas were ignored by the model.

Why is this useful? If a deepfake detector classifies an image as "Fake" but the heatmap highlights the background tree instead of the face, the model might be biased. Grad-CAM helps us verify that the model is looking at facial artifacts (eyes, skin texture, blending boundaries) to make its decision.


API Reference
The backend exposes a simple REST API for integration.

POST /predict
Uploads an image and returns the classification + visualization.

Request: Multipart/Form-Data

file: The image file (jpg, png, jpeg)

{
  "prediction": "Real",
  "confidence": 98.45,
  "heatmap_url": "http://localhost:5000/uploads/cam_result.jpg"
}
