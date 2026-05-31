# Physiotherapy Posture Monitoring System

This project is a real-time computer vision system designed to monitor patient posture during physiotherapy exercises. It uses MediaPipe for pose estimation and OpenCV for image processing.

## Project Structure
- `dataset/`: Place your video/image data here (e.g., Toronto Rehab Stroke Pose Dataset).
- `outputs/`: Stores performance graphs and processed outputs.
- `src/`:
  - `preprocessing.py`: Classical CV techniques (Blur, Canny, Thresholding).
  - `pose_detection.py`: MediaPipe Pose landmark detection.
  - `posture_analysis.py`: Joint angle calculation and posture logic.
  - `visualization.py`: Real-time UI overlay.
  - `evaluation.py`: Performance metrics and graphing.
  - `main.py`: Entry point for the application.
- `requirements.txt`: Python dependencies.

## Installation
1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the main application:
```bash
python src/main.py
```

## Features
- Real-time skeleton tracking.
- Automatic joint angle calculation (Elbow, Knee, Spine).
- Posture correctness feedback.
- Performance monitoring (FPS).
