import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm
import cv2
import numpy as np

# 1. Setup Device & Load Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = timm.create_model('efficientnet_b4', pretrained=False, num_classes=1)
model.load_state_dict(torch.load("efficientnet_deepfake_best.pth", map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load OpenCV Built-in Face Detector (Zero external dependencies/conflicts)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def predict_video(video_path, frame_skip=10):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Processing video: {video_path} ({total_frames} frames total, @{fps:.1f} fps)")

    frame_count = 0
    predictions = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Sample every Nth frame to speed up processing
        if frame_count % frame_skip == 0:
            h, w, _ = frame.shape
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            if len(faces) > 0:
                # Take the first detected face
                x, y, w_box, h_box = faces[0]
                
                x, y = max(0, x - 20), max(0, y - 20)
                x2, y2 = min(w, x + w_box + 40), min(h, y + h_box + 40)
                
                cropped_face = frame[y:y2, x:x2]
                if cropped_face.size > 0:
                    face_img = Image.fromarray(cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB))
                    input_tensor = transform(face_img).unsqueeze(0).to(device)

                    with torch.no_grad():
                        output = model(input_tensor).squeeze(1)
                        prob = torch.sigmoid(output).item()
                        predictions.append(prob)

        frame_count += 1

    cap.release()

    if not predictions:
        print("Result: No clear faces detected in the video.")
        return

    # Aggregate scores (average and max probability across sampled frames)
    avg_prob = np.mean(predictions)
    max_prob = np.max(predictions)
    
    is_fake = avg_prob >= 0.5 or max_prob >= 0.8
    
    print("\n--- Video Analysis Report ---")
    print(f"Frames analyzed with faces: {len(predictions)}")
    print(f"Average Fake Probability: {avg_prob * 100:.2f}%")
    print(f"Maximum Fake Probability in a frame: {max_prob * 100:.2f}%")
    print(f"Final Verdict: {'🚨 FAKE (Deepfake Detected)' if is_fake else '✅ REAL'}")

# Test your video by passing its path here:
# predict_video(r"C:\Users\Madhava Lingaa\Downloads\test_video.mp4")