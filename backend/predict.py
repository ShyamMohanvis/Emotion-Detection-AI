import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# For Hugging Face Model
from transformers import pipeline

# For Face Detection
import mediapipe as mp

MP_AVAILABLE = True

# Emotion Constants
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
EMOTIONS_CAP = [e.capitalize() for e in EMOTIONS]

EMOTION_COLORS = {
    "Happy": (136, 255, 0),    # BGR for Happy (rgba(0, 255, 136, 0.75))
    "Sad": (255, 184, 0),      # BGR for Sad
    "Angry": (90, 74, 255),    # BGR for Angry
    "Fear": (67, 159, 255),    # BGR for Fear
    "Surprise": (107, 107, 255),# BGR for Surprise
    "Neutral": (171, 154, 154),# BGR for Neutral
    "Disgust": (236, 85, 191)  # BGR for Disgust
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class FaceDetector:
    """MediaPipe (preferred) or Haarcascade (fallback) face detector."""
    def __init__(self):
        self._mp = None
        self._haar = None
        
        try:
            self._mp = mp.solutions.face_detection.FaceDetection(
                model_selection=1, # 1 for full-range (further faces)
                min_detection_confidence=0.5
            )
            print("Face detector: MediaPipe (high recall)")
        except Exception:
            MP_AVAILABLE = False
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self._haar = cv2.CascadeClassifier(cascade_path)
            print("Face detector: Haarcascade (fallback)")

    def detect(self, frame_bgr):
        """Returns list of (x, y, w, h) in pixel coordinates."""
        if self._mp:
            return self._detect_mediapipe(frame_bgr)
        return self._detect_haar(frame_bgr)

    def _detect_mediapipe(self, frame):
        h_img, w_img, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mp.process(rgb)
        
        boxes = []
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                xmin = max(0, int(bboxC.xmin * w_img))
                ymin = max(0, int(bboxC.ymin * h_img))
                w = min(w_img - xmin, int(bboxC.width * w_img))
                h = min(h_img - ymin, int(bboxC.height * h_img))
                if w > 0 and h > 0:
                    # Expand the bounding box slightly for better facial context
                    expansion_x = int(w * 0.1)
                    expansion_y = int(h * 0.1)
                    xmin = max(0, xmin - expansion_x)
                    ymin = max(0, ymin - expansion_y)
                    w = min(w_img - xmin, w + 2 * expansion_x)
                    h = min(h_img - ymin, h + 2 * expansion_y)
                    boxes.append((xmin, ymin, w, h))
        return boxes

    def _detect_haar(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        boxes = []
        for (x, y, w, h) in faces:
            expansion_x = int(w * 0.1)
            expansion_y = int(h * 0.1)
            x = max(0, x - expansion_x)
            y = max(0, y - expansion_y)
            w = min(frame.shape[1] - x, w + 2 * expansion_x)
            h = min(frame.shape[0] - y, h + 2 * expansion_y)
            boxes.append((x, y, w, h))
        return boxes


class EmotionDetector:
    def __init__(self, tta=False, temporal_window=5):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.classes = EMOTIONS_CAP
        self.num_classes = len(self.classes)
        self.use_tta = tta
        self.face_detector = FaceDetector()
        self.model = None
        self._load_model()
        
    def _load_model(self):
        print("Attempting to load Hugging Face ViT model (91.3% accuracy)...")
        try:
            self.hf_classifier = pipeline(
                "image-classification",
                model="dima806/facial_emotions_image_detection",
                device=0 if DEVICE == "cuda" else -1
            )
            print("Loaded Hugging Face ViT model successfully!")
            self.model = self.hf_classifier # Just indicating it's loaded
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None

    def predict_face(self, face_bgr):
        """Predict emotion probabilities from a BGR face crop."""
        if not self.model:
            return [1.0/self.num_classes] * self.num_classes
            
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        try:
            # We use HF pipeline and request all classes
            res = self.hf_classifier(pil_img, top_k=None)
            # HF returns list of dicts: [{'label': 'sad', 'score': 0.9}, ...]
            probs = [0.0] * self.num_classes
            for item in res:
                label_cap = item['label'].capitalize()
                if label_cap in self.classes:
                    idx = self.classes.index(label_cap)
                    probs[idx] = item['score']
            return probs
        except Exception as e:
            print(f"HF Prediction error: {e}")
            return [1.0/self.num_classes] * self.num_classes

    def process_frame(self, frame, enable_smoothing=False):
        """Detect faces, predict emotions, annotate frame."""
        faces = self.face_detector.detect(frame)
        results = []
        
        for (x, y, w, h) in faces:
            face_crop = frame[y:y+h, x:x+w]
            if face_crop.size == 0:
                continue
                
            probs = self.predict_face(face_crop)
            max_idx = np.argmax(probs)
            dom_emotion = self.classes[max_idx]
            confidence = int(probs[max_idx] * 100)
            
            color = EMOTION_COLORS.get(dom_emotion, (0, 255, 255))
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{dom_emotion}: {confidence}%", (x, max(10, y-10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        
            emotions_dict = {self.classes[i]: float(probs[i]) for i in range(self.num_classes)}
            results.append({
                "box": [int(x), int(y), int(w), int(h)],
                "dominant": dom_emotion,
                "confidence": confidence,
                "emotions": emotions_dict
            })
            
        return frame, results

    def process_video(self, video_path, output_filename):
        output_dir = os.path.join(self.base_dir, "outputs")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, output_filename)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"success": False, "error": "Cannot open video."}

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        # Process at 1 frame per second to maximize speed for video processing
        sample_rate = max(1, int(fps / 1.5))
        
        fourcc = cv2.VideoWriter_fourcc(*'vp80')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        emotion_counts = {cls: 0 for cls in self.classes}
        timeline_data = []
        total_faces = 0
        frame_idx = 0
        last_frame_annotated = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_rate == 0:
                annotated_frame, preds = self.process_frame(frame.copy())
                last_frame_annotated = annotated_frame
                ts = round(frame_idx / fps, 2)
                for pred in preds:
                    total_faces += 1
                    dom = pred["dominant"]
                    emotion_counts[dom] = emotion_counts.get(dom, 0) + 1
                    timeline_data.append({
                        "time": ts, "dominant": dom,
                        "confidence": pred["confidence"], "emotions": pred["emotions"]
                    })
            
            # Write annotated frame
            out.write(last_frame_annotated if last_frame_annotated is not None else frame)
            frame_idx += 1

        cap.release()
        out.release()

        total = sum(emotion_counts.values())
        return {
            "success": True,
            "output_filename": output_filename,
            "analytics": {
                "dominant_emotion": max(emotion_counts, key=emotion_counts.get) if total else "Neutral",
                "emotion_counts": emotion_counts,
                "emotion_percentages": {c: round(emotion_counts[c] / total * 100, 1) if total else 0.0 for c in self.classes},
                "timeline": timeline_data,
                "total_faces_detected": total_faces,
            }
        }

if __name__ == "__main__":
    detector = EmotionDetector(tta=False)
    print("Device:", DEVICE)
    print("Classes:", detector.classes)
    print("Model:", "Loaded" if detector.model else "Not found")
