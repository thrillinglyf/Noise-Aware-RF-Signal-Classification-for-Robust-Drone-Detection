import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import os
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Add models directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.models import BaselineCNN, NoiseAwareLiteCNN, get_model_size

# --- Configuration ---
DATA_DIR = Path("data/processed/synthetic")
MODEL_DIR = Path("models")
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def plot_confusion_matrix(model, val_loader, class_names, filename):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            
            # Handle tuple output for NoiseAwareLiteCNN
            if isinstance(outputs, tuple):
                outputs = outputs[0]
                
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Validation Set')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved confusion matrix to {filename}")

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10):
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            
            outputs = model(inputs)
            # Handle tuple output for NoiseAwareLiteCNN
            if isinstance(outputs, tuple):
                outputs = outputs[0]
                
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct / total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                
                # Handle tuple output for NoiseAwareLiteCNN
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                    
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = val_correct / val_total
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f} - Acc: {epoch_acc:.4f} - Val Acc: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            
    return model, best_acc

def measure_latency(model, input_size=(1, 3, 128, 128)):
    model.eval()
    dummy_input = torch.randn(input_size).to(DEVICE)
    # Warmup
    for _ in range(10):
        _ = model(dummy_input)
        
    start_time = time.time()
    n_runs = 100
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(dummy_input)
    end_time = time.time()
    
    latency = (end_time - start_time) / n_runs * 1000 # ms
    return latency

def main():
    if not DATA_DIR.exists():
        print(f"Error: Data directory {DATA_DIR} not found. Run preprocessing first.")
        return
        
    MODEL_DIR.mkdir(exist_ok=True)
    
    # Transforms
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Dataset
    full_dataset = datasets.ImageFolder(str(DATA_DIR), transform=transform)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    num_classes = len(full_dataset.classes)
    class_names = full_dataset.classes
    
    print(f"Starting training on {DEVICE} for {num_classes} classes...")
    
    # 1. Baseline Model
    print("\n--- Training BaselineCNN ---")
    baseline = BaselineCNN(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(baseline.parameters(), lr=LEARNING_RATE)
    baseline, baseline_acc = train_model(baseline, train_loader, val_loader, criterion, optimizer, EPOCHS)
    baseline_latency = measure_latency(baseline)
    baseline_size = get_model_size(baseline)
    torch.save(baseline.state_dict(), MODEL_DIR / "baseline_cnn.pth")
    plot_confusion_matrix(baseline, val_loader, class_names, "confusion_matrix_baseline.png")
    
    # 2. NoiseAwareLiteCNN
    print("\n--- Training NoiseAwareLiteCNN ---")
    lite = NoiseAwareLiteCNN(num_classes).to(DEVICE)
    optimizer = optim.Adam(lite.parameters(), lr=LEARNING_RATE)
    lite, lite_acc = train_model(lite, train_loader, val_loader, criterion, optimizer, EPOCHS)
    lite_latency = measure_latency(lite)
    lite_size = get_model_size(lite)
    torch.save(lite.state_dict(), MODEL_DIR / "lite_cnn.pth")
    plot_confusion_matrix(lite, val_loader, class_names, "confusion_matrix_lite.png")
    
    # 3. Model Quantization (Edge Optimization)
    print("\n--- Quantizing Model for Edge Deployment ---")
    lite.eval()
    # Move model to CPU for dynamic quantization
    lite_cpu = lite.to("cpu")
    # Apply dynamic quantization to Linear layers
    quantized_model = torch.quantization.quantize_dynamic(
        lite_cpu, {nn.Linear, nn.Conv2d}, dtype=torch.qint8
    )
    quantized_size = get_model_size(quantized_model)
    torch.save(quantized_model.state_dict(), MODEL_DIR / "lite_cnn_quantized.pth")
    print(f"Quantization complete! Size reduced from {lite_size:.2f}MB -> {quantized_size:.2f}MB")
    
    # Summary
    print("\n" + "="*70)
    print(f"{'Model':<25} | {'Acc':<10} | {'Latency':<12} | {'Size':<10}")
    print("-" * 70)
    print(f"{'Baseline':<25} | {baseline_acc:<10.4f} | {baseline_latency:<10.2f} ms | {baseline_size:<8.2f} MB")
    print(f"{'NoiseAwareLiteCNN':<25} | {lite_acc:<10.4f} | {lite_latency:<10.2f} ms | {lite_size:<8.2f} MB")
    print(f"{'Quantized LiteCNN (Edge)':<25} | {'N/A':<10} | {'N/A':<10}      | {quantized_size:<8.2f} MB")
    print("=" * 70)

if __name__ == "__main__":
    main()
