# Architecture & Technical Documentation

This document provides an in-depth technical overview of the **Emotion.AI** platform, detailing its component architecture, data flow, and underlying AI pipeline.

## 1. System Overview

The system is a decoupled Client-Server architecture:
*   **Frontend**: A pure HTML/CSS/Vanilla JS Single Page Application (SPA) providing a highly interactive, glassmorphic UI.
*   **Backend**: A Python Flask REST API that handles heavy computation, video processing, and model inference.
*   **AI Engine**: A hybrid pipeline utilizing Google MediaPipe (for spatial face detection) and a Hugging Face Vision Transformer (ViT) (for deep feature extraction and emotion classification).

---

## 2. Frontend Architecture

The frontend is designed to be lightweight, requiring no heavy frameworks (like React or Vue) while still delivering a premium, reactive user experience.

### Key Components:
*   **`index.html`**: The main DOM structure. It implements a tab-based navigation system (`Image Upload`, `Video Analytics`, `Live Webcam`).
*   **`css/style.css`**: Implements the dark-themed UI. Utilizes CSS variables for theme tokens, Flexbox/Grid for layout, and modern CSS properties (e.g., `backdrop-filter` for glassmorphism) to achieve the premium aesthetic.
*   **`js/app.js`**: The core logic controller. It manages:
    *   **State**: Tab switching and UI transitions.
    *   **Data Visualization**: Initializes and updates `Chart.js` instances (Pie chart, Bar chart, and Timeline Line chart) based on JSON responses.
    *   **WebRTC Integration**: Requests camera permissions, captures webcam frames onto a hidden HTML5 `<canvas>`, converts them to `base64`, and transmits them to the backend for real-time analysis.
    *   **Video Handling**: Manages FormData uploads for pre-recorded videos and handles the Blob response to initialize a local video player for the annotated output.

---

## 3. Backend REST API (Flask)

The `app.py` script serves as the bridge between the UI and the AI engine.

### API Endpoints:
1.  **`GET /`**: Serves the main `index.html` file.
2.  **`POST /predict_image`**:
    *   **Input**: JSON payload containing a `base64` encoded image.
    *   **Processing**: Decodes the base64 string into a NumPy array (OpenCV format) and passes it to the AI pipeline.
    *   **Output**: JSON array of detected faces, including bounding box coordinates, dominant emotion, and a dictionary of confidence scores for all 7 classes.
3.  **`POST /predict_video`**:
    *   **Input**: `multipart/form-data` containing a raw video file.
    *   **Processing**: Saves the file temporarily to `/uploads`. Passes the path to the video processing engine.
    *   **Output**: Returns a JSON object containing the path to the newly annotated video (`/outputs/...`), dominant video emotion, and timeline data for charting.
4.  **`GET /outputs/<filename>`**: Serves the processed `.webm` video files back to the client for native browser playback.

---

## 4. AI & Computer Vision Pipeline

The AI engine (`predict.py`) is where the heavy lifting occurs. It operates in a two-stage pipeline: **Localization** followed by **Classification**.

### Stage 1: Face Localization (MediaPipe)
Instead of relying on outdated, slow Haar Cascades, the system uses **Google's MediaPipe Face Detection**.
*   **Why MediaPipe?** It is highly robust against different lighting conditions and facial angles, and operates at real-time speeds (>30 FPS on CPU).
*   **Context Expansion**: Once MediaPipe returns a strict bounding box around the facial landmarks, the pipeline programmatically expands the box by **10%**. This ensures edge features like the jawline, chin, and eyebrows are not cropped out, providing maximum context to the classifier.

### Stage 2: Emotion Classification (Vision Transformer - ViT)
The cropped facial ROI (Region of Interest) is passed to a state-of-the-art transformer model.
*   **Model**: `google/vit-base-patch16-224-in21k` fine-tuned for facial expression recognition (`dima806/facial_emotions_image_detection`).
*   **Why ViT?** Unlike traditional Convolutional Neural Networks (CNNs) that process pixels locally, Vision Transformers divide the image into patches and use self-attention mechanisms to understand global relationships between facial features (e.g., how the curve of the mouth relates to the crinkling of the eyes).
*   **Metrics**: The model achieves an impressive **90.9%** overall accuracy across 7 classes: `Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, and `Surprise`.

### Video Optimization Engine
Processing videos frame-by-frame through a massive Transformer model is computationally expensive. To ensure reasonable processing times without requiring a dedicated GPU:
*   **Frame Sub-sampling**: The engine targets approximately **1.5 FPS**. It skips redundant frames (e.g., analyzing 1 frame out of every 20 for a 30 FPS video). 
*   **Native Web Rendering**: Processed frames are stitched back together using OpenCV's `VideoWriter`. Crucially, the engine uses the **`VP8` codec** inside a **`.webm`** container. This ensures that the generated annotated video is natively supported by HTML5 `<video>` tags across all modern browsers, eliminating playback errors.

---

## 5. Deployment Considerations

*   **Model Caching**: The Hugging Face pipeline automatically downloads the model weights (~300MB) on the very first execution and caches them locally (typically in `~/.cache/huggingface/hub`). Subsequent restarts are instantaneous.
*   **Stateless Processing**: The Flask API is stateless. Video uploads and outputs are written to disk temporarily. In a scalable production environment (e.g., AWS, GCP), these directories should be mapped to ephemeral storage or an S3 bucket with a TTL (Time-To-Live) policy to prevent disk saturation.
