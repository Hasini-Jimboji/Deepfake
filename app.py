import subprocess

print("Running video deepfake detection...\n")
subprocess.run(["python", "video_detector.py"])

print("\nRunning audio deepfake detection...\n")
subprocess.run(["python", "audio_detector.py"])