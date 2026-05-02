import numpy as np
import os
import scipy.signal as signal
from pathlib import Path
import pandas as pd

# --- Configuration ---
SAMPLE_RATE = 20e6  # 20 MHz
DURATION = 0.05     # 50 ms per sample
N_SAMPLES = int(SAMPLE_RATE * DURATION)
OUTPUT_DIR_SYNTH = Path("../data/raw/synthetic")
OUTPUT_DIR_HYBRID = Path("../data/raw/hybrid")

class RFGenerator:
    def __init__(self, sample_rate=SAMPLE_RATE, n_samples=N_SAMPLES):
        self.fs = sample_rate
        self.n = n_samples
        self.t = np.arange(self.n) / self.fs

    def _awgn(self, power_dbw, n=None):
        if n is None: n = self.n
        power_linear = 10 ** (power_dbw / 10)
        noise = (np.random.randn(n) + 1j * np.random.randn(n)) * np.sqrt(power_linear/2)
        return noise

    def generate_background(self, noise_power=-90):
        return self._awgn(noise_power)

    def generate_wifi(self, power=-60, n_bursts=3):
        sig = np.zeros(self.n, dtype=complex)
        burst_duration = int(self.fs * 0.002) 
        
        for _ in range(n_bursts):
            start = np.random.randint(0, self.n - burst_duration)
            # Optimized: Use random noise and filter it to simulate OFDM subcarriers
            # This is much faster than summing 64 sines
            burst = self._awgn(0, n=burst_duration)
            # Use 9.5MHz instead of 10MHz to avoid Nyquist boundary error (must be < 1)
            b, a = signal.butter(4, 9.5e6 / (self.fs / 2), btype='low')
            burst = signal.lfilter(b, a, burst)
            
            burst = burst * (10 ** (power / 20)) / np.std(burst)
            window = signal.windows.tukey(burst_duration, alpha=0.1)
            sig[start:start+burst_duration] += burst * window
            
        return sig

    def generate_dji_ocusync(self, power=-50):
        # Optimized: Simulating wideband OFDM using filtered noise
        # This approximates the spectral shape of OcuSync (10MHz) instantly
        sig = self._awgn(0)
        # Filter to 9.5MHz bandwidth to avoid Nyquist boundary error
        b, a = signal.butter(4, 9.5e6 / (self.fs / 2), btype='low')
        sig = signal.lfilter(b, a, sig)
        
        sig = sig * (10 ** (power / 20)) / np.std(sig)
        return sig

    def generate_fhss(self, power=-55, hop_rate=1000):
        sig = np.zeros(self.n, dtype=complex)
        samples_per_hop = int(self.fs / hop_rate)
        n_hops = int(np.ceil(self.n / samples_per_hop))
        channels = np.linspace(-8e6, 8e6, 40)
        
        for i in range(n_hops):
            start = i * samples_per_hop
            end = min((i + 1) * samples_per_hop, self.n)
            fc = np.random.choice(channels)
            t_hop = self.t[start:end]
            # Vectorized exponential
            sig[start:end] = np.exp(1j * 2 * np.pi * fc * t_hop) * (10 ** (power / 20))
            
        return sig

class HybridAugmentor:
    def __init__(self, sample_rate=SAMPLE_RATE):
        self.generator = RFGenerator(sample_rate=sample_rate)

    def augment_urban(self, base_signal):
        n = len(base_signal)
        wifi = self.generator.generate_wifi(power=-65, n_bursts=np.random.randint(2, 6))
        bg = self.generator.generate_background(noise_power=-85)
        return base_signal + wifi + bg

    def augment_jamming(self, base_signal):
        jamming = self.generator.generate_background(noise_power=-40)
        return base_signal + jamming

def main():
    print("--- Starting RF Data Generation ---")
    OUTPUT_DIR_SYNTH.mkdir(parents=True, exist_ok=True)
    gen = RFGenerator()
    n_samples_per_class = 150 # INCREASED FOR BETTER TRAINING
    
    classes = ['00_background', '01_wifi', '02_dji_ocusync', '03_fhss']
    
    for label in classes:
        print(f"Generating class: {label}...")
        class_dir = OUTPUT_DIR_SYNTH / label
        class_dir.mkdir(exist_ok=True)
        
        for i in range(n_samples_per_class):
            p_var = np.random.uniform(-5, 5)
            if label == '00_background': sig = gen.generate_background(-90 + p_var)
            elif label == '01_wifi': sig = gen.generate_wifi(-60 + p_var) + gen.generate_background(-90)
            elif label == '02_dji_ocusync': sig = gen.generate_dji_ocusync(-50 + p_var) + gen.generate_background(-90)
            elif label == '03_fhss': sig = gen.generate_fhss(-55 + p_var) + gen.generate_background(-90)
            
            np.save(class_dir / f"sample_{i:03d}.npy", sig.astype(np.complex64))
            if (i+1) % 50 == 0: print(f"  Processed {i+1}/{n_samples_per_class}...")

    print("\n--- Running Hybrid Augmentation ---")
    OUTPUT_DIR_HYBRID.mkdir(parents=True, exist_ok=True)
    demo_real = gen.generate_dji_ocusync(-50)
    augmentor = HybridAugmentor()
    
    for mode in ['clean', 'urban', 'jammed']:
        (OUTPUT_DIR_HYBRID / mode).mkdir(exist_ok=True)
        if mode == 'clean': sig = demo_real
        elif mode == 'urban': sig = augmentor.augment_urban(demo_real)
        else: sig = augmentor.augment_jamming(demo_real)
        np.save(OUTPUT_DIR_HYBRID / mode / f"dji_{mode}.npy", sig.astype(np.complex64))
        print(f"Created hybrid sample: {mode}")

    print("\nSUCCESS: All data generated.")

if __name__ == "__main__":
    main()
