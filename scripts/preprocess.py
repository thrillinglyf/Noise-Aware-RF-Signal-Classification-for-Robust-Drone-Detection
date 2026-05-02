import numpy as np
import os
import scipy.signal as signal
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# --- Configuration ---
DATA_DIRS = [
    Path("../data/raw/synthetic"),
    Path("../data/raw/hybrid")
]
PROCESSED_BASE_DIR = Path("../data/processed")
FS = 20e6  # 20 MHz
NPERSEG = 256
NOVERLAP = 128

def compute_spectrogram(sig, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP):
    """Compute log-magnitude spectrogram of a complex I/Q signal."""
    # Ensure signal is complex
    if not np.iscomplexobj(sig):
        sig = sig + 1j * np.zeros_like(sig)
        
    f, t, Zxx = signal.stft(sig, fs=fs, nperseg=nperseg, noverlap=noverlap, return_onesided=False)
    Zxx = np.fft.fftshift(Zxx, axes=0)
    mag = np.abs(Zxx)
    mag = np.maximum(mag, 1e-12)
    mag_db = 20 * np.log10(mag)
    return mag_db

def normalize_to_image(mag_db):
    """Normalize log-magnitude spectrogram to 0-255 uint8 for image saving."""
    min_val = mag_db.min()
    max_val = mag_db.max()
    if max_val > min_val:
        norm = (mag_db - min_val) / (max_val - min_val)
    else:
        norm = np.zeros_like(mag_db)
    img = (norm * 255).astype(np.uint8)
    return img

def load_signal(file_path):
    """Data-agnostic loader (handles .npy and DroneRF .csv)"""
    ext = file_path.suffix.lower()
    if ext == '.npy':
        return np.load(file_path)
    elif ext == '.csv':
        df = pd.read_csv(file_path, header=None)
        return df.values.flatten().astype(np.complex64)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

def main():
    for raw_dir in DATA_DIRS:
        if not raw_dir.exists():
            print(f"Skipping {raw_dir} (does not exist).")
            continue
            
        dataset_name = raw_dir.name # 'synthetic' or 'hybrid'
        processed_dir = PROCESSED_BASE_DIR / dataset_name
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        classes = [d for d in os.listdir(raw_dir) if (raw_dir / d).is_dir()]
        print(f"\nProcessing {dataset_name} dataset to {processed_dir}...")
        
        for cls in classes:
            in_class_dir = raw_dir / cls
            out_class_dir = processed_dir / cls
            out_class_dir.mkdir(exist_ok=True)
            
            # Find both NPY and CSV files
            files = list(in_class_dir.glob("*.npy")) + list(in_class_dir.glob("*.csv"))
            if not files:
                continue
                
            print(f"  -> Processing {len(files)} files for class '{cls}'...")
            
            for f in files:
                try:
                    sig = load_signal(f)
                    mag_db = compute_spectrogram(sig)
                    img_data = normalize_to_image(mag_db)
                    
                    out_path = out_class_dir / f.with_suffix('.png').name
                    plt.imsave(out_path, img_data, cmap='viridis')
                except Exception as e:
                    print(f"     Error processing {f.name}: {e}")
                    
    print("\nAll preprocessing complete!")

if __name__ == "__main__":
    main()
