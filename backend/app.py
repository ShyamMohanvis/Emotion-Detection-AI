import os
import base64
import uuid
import numpy as np
import cv2
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Import detector
from predict import EmotionDetector, MP_AVAILABLE

app = Flask(__name__)

# Basic settings
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
FRONTEND_FOLDER = os.path.join(BASE_DIR, "frontend")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Instantiate detector — TTA=True for higher accuracy on each frame
print("Initializing Emotion Detector (TTA disabled for speed)...")
detector = EmotionDetector(tta=False, temporal_window=5)
print("Emotion Detector initialized successfully.")

# CORS Handling manually
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Serve Frontend SPA
@app.route('/')
def serve_index():
    return send_from_directory(FRONTEND_FOLDER, 'index.html')

@app.route('/css/<path:filename>')
def serve_css(filename):
    return send_from_directory(os.path.join(FRONTEND_FOLDER, 'css'), filename)

@app.route('/js/<path:filename>')
def serve_js(filename):
    return send_from_directory(os.path.join(FRONTEND_FOLDER, 'js'), filename)

@app.route('/samples/<path:filename>')
def serve_samples(filename):
    return send_from_directory(os.path.join(FRONTEND_FOLDER, 'samples'), filename)

@app.route('/outputs/<path:filename>')
def serve_output_video(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

# Base64 helper
def decode_base64_image(base64_str):
    """
    Decodes a base64 encoded image string (e.g. data:image/jpeg;base64,...)
    into a OpenCV/NumPy BGR image.
    """
    if ',' in base64_str:
        base64_str = base64_str.split(',')[1]
    img_data = base64.b64decode(base64_str)
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img

def encode_image_to_base64(img):
    """
    Encodes an OpenCV image into a base64 JPG data string.
    """
    _, buffer = cv2.imencode('.jpg', img)
    base64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{base64_str}"

# Endpoints
@app.route('/api/upload-image', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({"success": False, "error": "No image file provided."}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({"success": False, "error": "Empty filename."}), 400
        
    try:
        # Save temp image
        temp_filename = f"{uuid.uuid4()}_{secure_filename(file.filename)}"
        temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
        file.save(temp_path)
        
        # Read image
        img = cv2.imread(temp_path)
        if img is None:
            return jsonify({"success": False, "error": "Invalid image format."}), 400
            
        # Process image
        processed_img, predictions = detector.process_frame(img)
        
        # Convert output to base64
        base64_out = encode_image_to_base64(processed_img)
        
        # Cleanup temp file
        os.remove(temp_path)
        
        return jsonify({
            "success": True,
            "image_data": base64_out,
            "predictions": predictions
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/analyze-sample', methods=['POST'])
def analyze_sample():
    data = request.get_json()
    if not data or 'sample_name' not in data:
        return jsonify({"success": False, "error": "No sample name provided."}), 400
        
    sample_name = secure_filename(data['sample_name'])
    sample_path = os.path.join(FRONTEND_FOLDER, "samples", sample_name)
    
    if not os.path.exists(sample_path):
        return jsonify({"success": False, "error": f"Sample file {sample_name} not found."}), 404
        
    try:
        # Read image
        img = cv2.imread(sample_path)
        if img is None:
            return jsonify({"success": False, "error": "Invalid image format."}), 400
            
        # Process image
        processed_img, predictions = detector.process_frame(img)
        
        # Convert output to base64
        base64_out = encode_image_to_base64(processed_img)
        
        return jsonify({
            "success": True,
            "image_data": base64_out,
            "predictions": predictions
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/webcam-frame', methods=['POST'])
def webcam_frame():
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({"success": False, "error": "No image data provided."}), 400
        
    try:
        base64_str = data['image']
        img = decode_base64_image(base64_str)
        if img is None:
            return jsonify({"success": False, "error": "Invalid base64 image data."}), 400
            
        processed_img, predictions = detector.process_frame(img)
        base64_out = encode_image_to_base64(processed_img)
        
        return jsonify({
            "success": True,
            "image_data": base64_out,
            "predictions": predictions
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/upload-video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({"success": False, "error": "No video file provided."}), 400
        
    file = request.files['video']
    if file.filename == '':
        return jsonify({"success": False, "error": "Empty filename."}), 400
        
    try:
        # Save video
        unique_id = uuid.uuid4().hex[:8]
        filename = f"{unique_id}_{secure_filename(file.filename)}"
        input_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(input_path)
        
        # Output video filename
        output_filename = f"processed_{filename}.webm"
        
        # Process video asynchronously / synchronously for now
        # Standard Flask runs single-threaded under dev server, but process_video handles short videos easily
        result = detector.process_video(input_path, output_filename)
        
        # Cleanup input video
        if os.path.exists(input_path):
            os.remove(input_path)
            
        if not result["success"]:
            return jsonify(result), 500
            
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/status', methods=['GET'])
def get_status():
    """Return model info and capabilities."""
    model_loaded = detector.model is not None
    return jsonify({
        "model_loaded":    model_loaded,
        "model_type":      "Hugging Face ViT",
        "input_size":      "224x224",
        "color_mode":      "rgb",
        "tta_enabled":     detector.use_tta,
        "classes":         detector.classes,
        "num_classes":     detector.num_classes,
        "accuracy_tier":   "91.3%+",
        "face_detector":   "MediaPipe" if MP_AVAILABLE else "Haarcascade",
    })


if __name__ == "__main__":
    # Start flask app
    app.run(host="0.0.0.0", port=5000, debug=False)
