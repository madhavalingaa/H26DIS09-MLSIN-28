🛡️ BCR-ARL: Biomechanical Cross-Reconstruction via Agentic Reinforcement Learning
Real-time, edge-to-cloud anomaly detection system designed to intercept AI-generated deepfake impersonation fraud in the Indian UPI ecosystem.

📌 Problem Statement
UPI (Unified Payments Interface) frauds have surged in India, with scammers increasingly utilizing sophisticated AI-powered voice cloning and deepfake video impersonations to manipulate victims. Traditional bank security mechanisms struggle to prevent these attacks because the victims, deceived by a familiar face or authority figure, authorize the real-time transfers themselves.

BCR-ARL solves this by providing real-time intervention at the moment of deception. By analyzing the biomechanical synchrony between a speaker's mouth movements and their spoken phonemes, the system flags physically impossible manipulations (deepfakes) and triggers a consumer-facing warning before the UPI transfer can be authorized.

🏗️ System Architecture
The project utilizes a hybrid edge/cloud architecture built entirely on a One-Class Anomaly Detection paradigm. The model is trained exclusively on genuine human biomechanics, meaning it identifies deepfakes not by recognizing specific artifacts, but by measuring deviations from the natural laws of human speech physics.

Tier 1: On-Device BCR Client Agent (The Edge)
Located on the consumer's mobile device, this agent prioritizes privacy and bandwidth:

Uses mobile-optimized MediaPipe (face_landmarker.task) to extract 3D facial landmarks from the live video stream.

Crops and standardizes a 96×96 pixel representation of the speaker's lips.

Samples and resamples live microphone audio.

Aggregates this data into lightweight numerical tensors and transmits them to the server via HTTPS, ensuring raw video is never streamed.

Tier 2: Inference Engine (Centralized API Server)
A centralized FastAPI CPU backend that calculates the mathematical anomalies:

Patcher Layer: Ingests the 96x96 lip tensor and deliberately masks 75% of the visual patches.

Audio Processing: Uses a Hugging Face Wav2Vec2 Base Model to extract audio phonemes.

Cross-Modal Transformer Decoder: Attempts to mathematically reconstruct the 75% hidden lip patches driven strictly by the audio phonemes.

Anomaly Scoring: Calculates the Mean Squared Error (MSE) between the reconstructed patches and the ground-truth hidden patches.

Fraud Interceptor: If the MSE spikes above a calibrated threshold, the caller lacks true biomechanical synchrony (a deepfake). The server immediately returns a deepfake_detected: True flag, triggering an on-device intervention warning.

💻 Tech Stack
Backend API: Python 3.9+, FastAPI, Uvicorn, Pydantic

Deep Learning Inference: PyTorch (torch, torch.nn), Hugging Face Transformers

Edge Pre-processing: JavaScript / Flutter, Google MediaPipe Tasks API

Training Calibration: PyTorch Lightning, AdamW Optimizer

📂 Repository Structure
Plaintext
bcr-arl-deepfake-prevention/
│
├── tier1_edge_agent/               # Mobile/Web client application
│   ├── app.js                      # MediaPipe integration & Tensor aggregation
│   └── intervention_ui/            # UPI Fraud Warning interface assets
│
├── tier2_inference_backend/        # FastAPI Server & Core Neural Logic
│   ├── main.py                     # Uvicorn entry point & /analyze_stream endpoint
│   ├── train.py                    # One-class anomaly training script
│   └── assets/                     
│       └── bcr_final.pth           # Trained PyTorch architecture weights
│
├── test_endpoint.py                # Pipeline verification script (sends mock tensors)
├── requirements.txt                # Python dependencies
└── README.md
🚀 Getting Started (Local & Google Colab)
1. Install Dependencies
Clone the repository and install the required server dependencies:

Bash
git clone https://github.com/yourusername/bcr-arl-deepfake-prevention.git
cd bcr-arl-deepfake-prevention
pip install fastapi uvicorn pydantic-settings httpx requests torch
2. Generate Mock Weights for Testing
If you are developing the backend and haven't finished training the complete model, you can instantly generate a mock bcr_final.pth file to unblock pipeline testing:

Bash
python -c "
import os, torch, torch.nn as nn
os.makedirs('tier2_inference_backend/assets', exist_ok=True)
class DummyPatcher(nn.Module):
    def __init__(self): super().__init__(); self.proj = nn.Linear(768, 256)
class DummyDecoder(nn.Module):
    def __init__(self): 
        super().__init__()
        self.head = nn.Linear(256, 768)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 256))
torch.save({
    'patcher_state_dict': DummyPatcher().state_dict(),
    'decoder_state_dict': DummyDecoder().state_dict(),
}, 'tier2_inference_backend/assets/bcr_final.pth')
"
3. Run the Inference Server
Launch the FastAPI server locally:

Bash
uvicorn tier2_inference_backend.main:app --host 127.0.0.1 --port 8000
4. Verify the Pipeline
In a separate terminal, execute the test script to ensure the tensor ingestion, MSE calculation, and JSON response loop is fully operational:

Bash
python test_endpoint.py
🧠 Training & Calibration
To train the core network, run python tier2_inference_backend/train.py.

🚨 CRITICAL: This system operates on One-Class Anomaly Detection. The train.py script requires the FakeAVCeleb dataset, but it is programmed to strictly filter and load ONLY the RealVideo-RealAudio directories. Do not introduce fake video data into the training loop, or the model will fail to establish a baseline for authentic human biomechanics.
