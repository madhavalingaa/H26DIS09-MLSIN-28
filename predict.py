import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm

# 1. Define device and load architecture
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = timm.create_model('efficientnet_b4', pretrained=False, num_classes=1)

# 2. Load your trained weights
model.load_state_dict(torch.load("efficientnet_deepfake_best.pth", map_location=device))
model = model.to(device)
model.eval()

# 3. Define the same validation transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor).squeeze(1)
        prob = torch.sigmoid(output).item()

    # Threshold at 0.5 (>= 0.5 is Fake, < 0.5 is Real)
    label = "Fake (Deepfake Detected)" if prob >= 0.5 else "Real"
    confidence = prob if prob >= 0.5 else 1 - prob
    
    print(f"Prediction: {label}")
    print(f"Confidence Score: {confidence * 100:.2f}%")

# Test with an image path
# predict_image(r"path_to_test_face.jpg")