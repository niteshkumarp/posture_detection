import urllib.request
import os

def download_model():
    model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    model_path = os.path.join("src", "pose_landmarker.task")
    
    if not os.path.exists(model_path):
        print(f"Downloading model to {model_path}...")
        urllib.request.urlretrieve(model_url, model_path)
        print("Download complete.")
    else:
        print("Model already exists.")

if __name__ == "__main__":
    download_model()
