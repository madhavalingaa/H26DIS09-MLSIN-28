import os
import base64
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm
import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# 1. Setup Device & Load Trained Deepfake Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading model on device: {device}")

model = timm.create_model('efficientnet_b4', pretrained=False, num_classes=1)
model.load_state_dict(torch.load("efficientnet_deepfake_best.pth", map_location=device))
model = model.to(device)
model.eval()

# Preprocessing Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load OpenCV Face Detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Extract Face with Full-Image Fallback
def extract_face_from_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    h, w, _ = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))
    
    # Fallback to entire image if face detection fails on low-res thumbnails
    if len(faces) == 0:
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    x, y, w_box, h_box = faces[0]
    x, y = max(0, x - 20), max(0, y - 20)
    x2, y2 = min(w, x + w_box + 40), min(h, y + h_box + 40)
    
    cropped_face = image[y:y2, x:x2]
    if cropped_face.size == 0:
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
    return Image.fromarray(cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB))

# 3. Main Endpoint Supporting Base64 JSON and Multipart Form Data
@app.route('/api/predict', methods=['POST'])
def api_predict():
    temp_path = "temp_extension_media.jpg"
    
    try:
        # Check for Base64 input from Background Service Worker
        if request.is_json and 'image_base64' in request.json:
            base64_str = request.json['image_base64']
            if ',' in base64_str:
                base64_str = base64_str.split(',')[1]
            
            img_bytes = base64.b64decode(base64_str)
            with open(temp_path, "wb") as f:
                f.write(img_bytes)
        elif 'file' in request.files:
            file = request.files['file']
            file.save(temp_path)
        else:
            return jsonify({'error': 'No image data provided'}), 400

        # Process Image
        face_image = extract_face_from_image(temp_path)
        if face_image is None:
            return jsonify({'error': 'Failed to process image'}), 400
        
        input_tensor = transform(face_image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor).squeeze(1)
            prob = torch.sigmoid(output).item()
        
        is_fake = prob >= 0.5
        confidence = prob if is_fake else 1 - prob

        return jsonify({
            'is_fake': bool(is_fake),
            'confidence': float(confidence * 100)
        })

    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return jsonify({'error': 'Internal server error processing image'}), 500

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)