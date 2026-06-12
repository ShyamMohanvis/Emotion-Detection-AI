# Architecture & Technical Documentation

This document provides an in-depth technical overview of the **Emotion.AI** platform, detailing its component architecture, data flow, and underlying AI pipeline.

## 1. System Architecture Overview

The system utilizes a decoupled Client-Server architecture. The frontend acts as an interactive presentation layer, while the backend acts as a highly specialized computational engine for machine learning inference.

```mermaid
graph TD
    subgraph Client [Frontend UI]
        UI[HTML5 / CSS3 Glassmorphic UI]
        JS[app.js - Vanilla JS Logic]
        Chart[Chart.js - Analytics Data Viz]
        WebRTC[WebRTC - Live Webcam Feed]
        
        UI --> JS
        JS --> Chart
        WebRTC -.-> JS
    end

    subgraph API [Flask REST API - app.py]
        Router[HTTP Router & File Handler]
        ImageAPI[POST /predict_image]
        VideoAPI[POST /predict_video]
        Output[GET /outputs]
        
        Router --> ImageAPI
        Router --> VideoAPI
        Router --> Output
    end

    subgraph AI [Computer Vision Pipeline - predict.py]
        FaceDetect[MediaPipe Face Detection]
        ViT[Hugging Face ViT Classifier]
        VideoProcessing[OpenCV Frame Processor & VP8 Codec]
    end

    %% Connections
    JS -- JSON (Base64) --> ImageAPI
    JS -- FormData (File) --> VideoAPI
    ImageAPI --> FaceDetect
    VideoAPI --> VideoProcessing
    VideoProcessing --> FaceDetect
    FaceDetect -- Cropped Face --> ViT
    ViT -- Metrics --> Router
```

---

## 2. API Data Flow (Sequence Diagram)

Below is the execution sequence when a user uploads a video file. This demonstrates the asynchronous, non-blocking nature of the frontend while the backend performs intense frame-by-frame processing.

```mermaid
sequenceDiagram
    participant User
    participant Frontend (app.js)
    participant Flask (app.py)
    participant CV Pipeline (predict.py)
    participant Disk Storage

    User->>Frontend (app.js): Uploads Video File
    Frontend (app.js)->>Frontend (app.js): Displays Loading Spinner
    Frontend (app.js)->>Flask (app.py): POST /predict_video (multipart/form-data)
    
    Flask (app.py)->>Disk Storage: Saves raw video to /uploads
    Flask (app.py)->>CV Pipeline (predict.py): analyze_video(filepath)
    
    loop Every 20th Frame (~1.5 FPS)
        CV Pipeline (predict.py)->>CV Pipeline (predict.py): OpenCV reads frame
        CV Pipeline (predict.py)->>CV Pipeline (predict.py): MediaPipe detects face
        CV Pipeline (predict.py)->>CV Pipeline (predict.py): Hugging Face ViT classifies emotion
        CV Pipeline (predict.py)->>CV Pipeline (predict.py): OpenCV draws bounding box & labels
    end
    
    CV Pipeline (predict.py)->>Disk Storage: Saves annotated video to /outputs (WebM/VP8)
    CV Pipeline (predict.py)->>Flask (app.py): Returns (Output Path, Timeline JSON, Dominant Emotion)
    
    Flask (app.py)-->>Frontend (app.js): HTTP 200 OK (JSON Response)
    Frontend (app.js)->>Frontend (app.js): Renders Chart.js Timeline
    Frontend (app.js)->>User: Displays Annotated Video Player
```

---

## 3. Frontend Architecture Details

The frontend is designed to be lightweight, requiring no heavy frameworks (like React or Vue) while still delivering a premium, reactive user experience.

### Key Components:
*   **`index.html`**: The main DOM structure. It implements a tab-based navigation system (`Image Upload`, `Video Analytics`, `Live Webcam`).
*   **`css/style.css`**: Implements the dark-themed UI. Utilizes CSS variables for theme tokens, Flexbox/Grid for layout, and modern CSS properties (e.g., `backdrop-filter` for glassmorphism) to achieve the premium aesthetic.
*   **`js/app.js`**: The core logic controller. It manages:
    *   **State**: Tab switching and UI transitions.
    *   **Data Visualization**: Initializes and updates `Chart.js` instances (Pie chart, Bar chart, and Timeline Line chart) based on JSON responses.
    *   **WebRTC Integration**: Requests camera permissions, captures webcam frames onto a hidden HTML5 `<canvas>`, converts them to `base64`, and transmits them to the backend for real-time analysis.

---

## 4. AI & Computer Vision Pipeline

The AI engine (`predict.py`) operates in a strict, highly optimized two-stage pipeline: **Localization** followed by **Classification**.

```mermaid
flowchart LR
    Input[Raw Image / Frame] --> Stage1
    
    subgraph Stage1 [1. Localization]
        MP[MediaPipe Face Detection]
        Crop[Crop to Bounding Box]
        Expand[Expand Box by 10%]
        
        MP --> Crop --> Expand
    end
    
    Stage1 --> Stage2
    
    subgraph Stage2 [2. Classification]
        HF[Hugging Face Transformer]
        ViT(ViT-Base Patch 16)
        Softmax[Softmax Probability Array]
        
        HF -. loads .-> ViT
        ViT --> Softmax
    end
    
    Stage2 --> Output[JSON Metrics & Annotated Frame]
```

### Stage 1: Face Localization (MediaPipe)
Instead of relying on outdated, slow Haar Cascades, the system uses **Google's MediaPipe Face Detection**.
*   **Why MediaPipe?** It is highly robust against different lighting conditions and facial angles, and operates at real-time speeds (>30 FPS on CPU).
*   **Context Expansion**: Once MediaPipe returns a strict bounding box around the facial landmarks, the pipeline programmatically expands the box by **10%**. This ensures edge features like the jawline, chin, and eyebrows are not cropped out, providing maximum context to the classifier.

### Stage 2: Emotion Classification (Vision Transformer - ViT)
The cropped facial ROI (Region of Interest) is passed to a state-of-the-art transformer model.
*   **Model**: `google/vit-base-patch16-224-in21k` fine-tuned for facial expression recognition (`dima806/facial_emotions_image_detection`).
*   **Why ViT?** Unlike traditional Convolutional Neural Networks (CNNs) that process pixels locally, Vision Transformers divide the image into patches and use self-attention mechanisms to understand global relationships between facial features (e.g., how the curve of the mouth relates to the crinkling of the eyes).
*   **Metrics**: The model achieves an impressive **90.9%** overall accuracy across 7 classes: `Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, and `Surprise`.

---

## 5. Deployment Considerations & Optimizations

*   **Native Web Rendering**: Processed frames are stitched back together using OpenCV's `VideoWriter`. Crucially, the engine uses the **`VP8` codec** inside a **`.webm`** container. This ensures that the generated annotated video is natively supported by HTML5 `<video>` tags across all modern browsers.
*   **Model Caching**: The Hugging Face pipeline automatically downloads the model weights (~300MB) on the very first execution and caches them locally (typically in `~/.cache/huggingface/hub`). Subsequent restarts are instantaneous.
*   **Stateless Processing**: The Flask API is stateless. Video uploads and outputs are written to disk temporarily. In a scalable production environment (e.g., AWS, GCP), these directories should be mapped to ephemeral storage or an S3 bucket with a TTL (Time-To-Live) policy to prevent disk saturation.
