import eventlet
eventlet.monkey_patch()

from flask import Flask, render_template
from flask_socketio import SocketIO
import random
import string
import time
import sys
import os
from pathlib import Path
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms

import matplotlib
matplotlib.use('Agg') # Use non-interactive backend for headless plotting
import matplotlib.pyplot as plt
import io
import base64

# Add parent to path for model imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.models import NoiseAwareLiteCNN

app = Flask(__name__)
app.config['SECRET_KEY'] = 'rf_drone_c2_secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# --- Configuration ---
MODEL_PATH = Path("../models/lite_cnn.pth")
DATA_DIR = Path("../data/processed")
DEVICE = torch.device("cpu") # Use CPU for dashboard inference

CLASS_MAP = {
    0: "Background Noise",
    1: "Wi-Fi (802.11)",
    2: "DJI OcuSync",
    3: "Generic FHSS"
}

def load_ai_model():
    print(f"[AI] Loading model from {MODEL_PATH}...")
    model = NoiseAwareLiteCNN(num_classes=4)
    if MODEL_PATH.exists():
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
        model.eval()
        print("[AI] Model loaded successfully.")
    else:
        print("[AI] WARNING: Model weights not found. Using untrained model for demo.")
    return model

def get_random_spectrogram():
    """Finds a random .png file from the processed data directory."""
    try:
        all_files = list(DATA_DIR.rglob("*.png"))
        if not all_files:
            return None
        return random.choice(all_files)
    except Exception as e:
        print(f"[AI] Error finding image: {e}")
        return None

def generate_threat_id():
    return "THT-" + ''.join(random.choices(string.digits, k=4))

def live_inference(model):
    """Background thread: runs AI inference on real images and emits results."""
    print("[SIM] Live AI Inference started.")
    
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    while True:
        eventlet.sleep(random.uniform(2.0, 4.0)) # Slightly longer to allow visual inspection
        
        img_path = get_random_spectrogram()
        if not img_path:
            eventlet.sleep(5)
            continue
            
        try:
            # 1. Load Image
            image = Image.open(img_path).convert('RGB')
            input_tensor = transform(image).unsqueeze(0).to(DEVICE)
            
            # --- XAI: Enable gradients for Saliency Map ---
            input_tensor.requires_grad_()
            
            # 2. AI Inference
            fused_logits, noise_penalty = model(input_tensor, return_penalty=True)
            
            probabilities = F.softmax(fused_logits, dim=1)[0]
            max_prob, predicted_idx = torch.max(probabilities, 0)
            
            # 3. Generate Heatmap (Saliency)
            # Backpropagate the prediction back to the input image
            fused_logits[0, predicted_idx].backward()
            saliency, _ = torch.max(input_tensor.grad.data.abs(), dim=1)
            
            # Normalize for visualization
            saliency = saliency.squeeze().cpu().numpy()
            saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
            
            # Plot and encode to base64
            plt.figure(figsize=(2, 2))
            plt.imshow(saliency, cmap='magma') # 'magma' or 'hot' looks great in dark mode
            plt.axis('off')
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, facecolor='#020810')
            plt.close()
            buf.seek(0)
            heatmap_b64 = base64.b64encode(buf.read()).decode('utf-8')
            
            # --- Prepare Payload ---
            conf_pct = max_prob.item() * 100
            noise_lvl = noise_penalty.item() * 100 
            predicted_class = CLASS_MAP.get(predicted_idx.item(), "Unknown")
            
            threat = {
                "id": generate_threat_id(),
                "type": predicted_class,
                "noise_level": round(noise_lvl, 1),
                "confidence": round(conf_pct, 1),
                "angle": round(random.uniform(0, 360), 1),
                "timestamp": time.strftime("%H:%M:%S"),
                "heatmap": heatmap_b64 # New XAI feature
            }

            print(f"[AI] Processed -> {threat['type']} (Conf: {threat['confidence']}%) | XAI Gen Complete.")
            socketio.emit('threat_alert', threat)
            
        except Exception as e:
            print(f"[AI] Inference error: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('connect')
def handle_connect():
    print("[WS] Client connected.")

@socketio.on('disconnect')
def handle_disconnect():
    print("[WS] Client disconnected.")

if __name__ == '__main__':
    ai_model = load_ai_model()
    socketio.start_background_task(live_inference, ai_model)
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
