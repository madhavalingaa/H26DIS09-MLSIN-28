import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import timm

class FaceForensicsDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)

if __name__ == '__main__':
    base_dir = r"C:\Users\Madhava Lingaa\dataset_ff\Frames(cropped+aligned)"

    real_folders = ["Original"]
    fake_folders = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]

    file_paths = []
    labels = []

    print("Scanning dataset directories...")
    for folder in real_folders:
        folder_path = os.path.join(base_dir, folder)
        if os.path.exists(folder_path):
            for root, _, files in os.walk(folder_path):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        file_paths.append(os.path.join(root, file))
                        labels.append(0)

    for folder in fake_folders:
        folder_path = os.path.join(base_dir, folder)
        if os.path.exists(folder_path):
            for root, _, files in os.walk(folder_path):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        file_paths.append(os.path.join(root, file))
                        labels.append(1)

    print(f"Total images found: {len(file_paths)}")

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        file_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = FaceForensicsDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = FaceForensicsDataset(val_paths, val_labels, transform=val_transform)

    # SPEED OPTIMIZATION: num_workers=2 & pin_memory=True speeds up data feeding
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = timm.create_model('efficientnet_b4', pretrained=True, num_classes=1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # SPEED OPTIMIZATION: GradScaler for Automatic Mixed Precision (AMP)
    scaler = torch.cuda.amp.GradScaler()

    epochs = 5
    best_val_loss = float('inf')

    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets in tqdm(train_loader, desc="Training"):
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            optimizer.zero_grad()

            # SPEED OPTIMIZATION: Run forward pass under autocast (Tensor Core acceleration)
            with torch.cuda.amp.autocast():
                outputs = model(images).squeeze(1)
                loss = criterion(outputs, targets)

            # Scale loss and backpropagate using AMP scaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            preds = torch.sigmoid(outputs) >= 0.5
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc="Validation"):
                images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

                with torch.cuda.amp.autocast():
                    outputs = model(images).squeeze(1)
                    loss = criterion(outputs, targets)

                val_running_loss += loss.item() * images.size(0)
                preds = torch.sigmoid(outputs) >= 0.5
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)

        val_loss = val_running_loss / val_total
        val_acc = val_correct / val_total

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "efficientnet_deepfake_best.pth")
            print("--> Saved new best model weights (efficientnet_deepfake_best.pth)")