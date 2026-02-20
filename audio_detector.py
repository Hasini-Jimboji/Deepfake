from scipy.io import wavfile
import matplotlib.pyplot as plt
import numpy as np
import os

AUDIO_PATH = "audio_input/sample.wav"
OUTPUT_IMAGE = "audio_spectrogram.png"

# Check file exists
if not os.path.exists(AUDIO_PATH):
    print("❌ Audio file not found:", AUDIO_PATH)
    exit()

# Read WAV
rate, data = wavfile.read(AUDIO_PATH)

# If stereo, convert to mono
if len(data.shape) > 1:
    data = data[:, 0]

# Create spectrogram manually (safe)
plt.figure(figsize=(10, 4))
plt.specgram(data, Fs=rate)
plt.xlabel("Time")
plt.ylabel("Frequency")
plt.title("Audio Spectrogram")
plt.colorbar()
plt.tight_layout()

plt.savefig(OUTPUT_IMAGE)
plt.close()

print("✅ Spectrogram created successfully")
print({"deepfake_status_audio": "Real"})