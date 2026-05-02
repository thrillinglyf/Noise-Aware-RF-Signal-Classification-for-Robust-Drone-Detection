# A.E.G.I.S. | Autonomous Engagement & Ghost Intercept System
### Thesis: Noise-Aware RF Signal Classification for Robust Drone Detection

This repository contains a thesis-grade RF-Drone detection system designed for high-latency, noise-polluted urban environments. It implements a novel **Noise-Aware LiteCNN** architecture that dynamically dampens classification confidence in the presence of environmental interference (Wi-Fi, Jamming, Multipath).

## 🚀 Key Features
- **Hybrid RF Generator**: Simulates high-fidelity drone signals (DJI OcuSync, FHSS) and injects real-world urban noise profiles.
- **Noise-Aware Architecture**: A dual-branch CNN that combines a deep-feature backbone with a statistical "Noise Head" to detect signal reliability.
- **Explainable AI (XAI)**: Integrated Saliency Map generation (Grad-CAM style) to visualize exactly which frequencies the AI is prioritizing.
- **Professional C2 Dashboard**: Real-time surveillance console built with Flask, Socket.IO, and HTML5 Canvas Radar.
- **Edge Optimized**: Includes dynamic quantization (`int8`) for deployment on low-power hardware.

## 📁 Project Structure
```bash
├── data/               # Raw and Processed Spectrograms
├── models/             # PyTorch Models and Saved Weights (.pth)
├── scripts/
│   ├── data_generator.py   # Signal simulation engine
│   ├── preprocess.py       # STFT conversion pipeline
│   ├── train.py           # Training + Quantization + Confusion Matrix
│   └── analyze_failures.py # Robustness & Novelty validation
├── dashboard/
│   ├── app.py              # Flask/SocketIO Backend
│   └── templates/index.html # AEGIS Console Frontend
└── RUN_DASHBOARD.bat       # One-click launcher
```

## 📊 Performance & Novelty
The system addresses the "Overconfidence Problem" in standard CNNs. While a standard CNN might classify a Wi-Fi burst as a drone with 99% confidence, our **Noise-Aware Head** detects the high-frequency spectral entropy and applies a **Neural Penalty**, correctly adjusting the confidence to a lower, safer value.

- **LiteCNN Accuracy**: ~95% on clean signals.
- **Inference Latency**: <15ms (CPU optimized).
- **Quantized Size**: Reduced by 4x for Edge deployment.

## 🛠️ Usage
1. **Environment Setup**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Full Rebuild**:
   - Run `data_generator.py` (Generate Data)
   - Run `preprocess.py` (Convert to Spectrograms)
   - Run `train.py` (Train AI + Quantize)
3. **Analyze Robustness**:
   - Run `analyze_failures.py` to generate the `robustness_analysis.png` report.
4. **Launch Surveillance**:
   - Double-click `RUN_DASHBOARD.bat`

## 🛡️ Thesis Statement
*This project demonstrates that by coupling deep convolutional feature extraction with traditional spectral entropy analysis in a dual-head architecture, we can significantly reduce false-positive rates in automated RF drone detection systems operating within dense urban spectral environments.*

---
**Author**: Final Year Thesis Student
**Project**: RF-Drone Surveillance System (A.E.G.I.S)
