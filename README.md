# Emotion.AI - Deep Facial Expression Analytics

Emotion.AI is a full-stack, end-to-end computer vision application that analyzes human facial expressions from images, pre-recorded videos, and live webcam streams. It features a Hugging Face Vision Transformer (ViT) pipeline for state-of-the-art accuracy (91.3%), MediaPipe for ultra-fast face detection, a Flask API backend, and a premium dark-themed interactive dashboard.

---

## 🚀 Key Features

*   **Single Image Analyzer**: Drag & drop any photo to locate faces and classify expressions instantly.
*   **Video File Processor**: Upload pre-recorded videos to generate annotated output files (`.webm` for native browser playback) alongside frame-by-frame emotion timeline data.
*   **Live Webcam Tracker**: Real-time browser webcam streaming. Captures frames client-side and processes them through the Vision Transformer pipeline.
*   **Analytics Dashboard**: Visualizes classification stats dynamically using **Chart.js**:
    *   **Metrics**: Dominant Emotion, Average Confidence, and Faces Detected.
    *   **Charts**: Emotion Distribution (Doughnut), Expression Strengths (Horizontal Bar), and Timeline Dynamics (Line chart for videos).
*   **Production-Ready Vision Pipeline**:
    *   *Face Detection*: Utilizes Google's MediaPipe for high-recall spatial face tracking, with an OpenCV Haarcascade fallback.
    *   *Emotion Classification*: Powered by a fine-tuned Hugging Face Vision Transformer (`dima806/facial_emotions_image_detection`), predicting 7 distinct emotions (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise).

---

## 🛠️ Project Structure

```text
EmotionDetection/
│
├── models/                   # Folder for evaluation metrics
│   └── classification_report.txt
│
├── backend/                  # Python API and AI pipeline
│   ├── app.py                # Flask Server & Routes
│   ├── predict.py            # Face detection (MediaPipe) & ViT CNN engine
│   └── requirements.txt      # Python dependencies list
│
├── frontend/                 # Client UI files
│   ├── index.html            # Main SPA dashboard
│   ├── css/
│   │   └── style.css         # Modern, glassmorphic styles
│   ├── js/
│   │   └── app.js            # Video uploads & WebRTC streaming logic
│   └── samples/              # Quick-try sample images
│
├── eval_model.py             # Local end-to-end evaluation script
└── README.md                 # Project Documentation (this file)
```

---

## 🧠 AI Architecture

1.  **Face Localization**: Google MediaPipe Face Detection extracts the bounding box of the face. The bounding box is dynamically expanded by 10% to capture essential facial context (jawline, eyebrows).
2.  **Feature Extraction & Classification**: The face crop is passed through a Hugging Face Vision Transformer (ViT) `google/vit-base-patch16-224-in21k` base model, which has been fine-tuned on 25k+ images for facial expression recognition.
3.  **Analytics Synthesis**: The raw softmax probabilities are normalized and returned to the frontend for dynamic data visualization.

---

## ⚡ Quick Start

### 1. Install Dependencies
Open your terminal and run:
```bash
pip install -r backend/requirements.txt
```

### 2. Launch the Web Application
Start the Flask API server. (The Hugging Face model weights will automatically download and cache on the first run).
```bash
python backend/app.py
```
Open your browser and navigate to:
👉 **[http://localhost:5000](http://localhost:5000)**

### 3. Run Local Evaluation
To test the pipeline against the local sample images and view accuracy metrics:
```bash
python eval_model.py
```

---

## 📈 Model Specifications

*   **Architecture**: Vision Transformer (ViT-Base Patch 16)
*   **Overall Accuracy**: `90.92%` (Tested on FER test set)
*   **Classes**: 7 (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise)
*   **Video Sampling Rate**: ~1.5 FPS optimizations for rapid video timeline processing.
