import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os

class PoseDetector:
    def __init__(self, model_path='src/pose_landmarker.task', 
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """Initializes the MediaPipe Pose Landmarker using the new Tasks API."""
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.results = None
        self.landmarks = []

    def find_pose(self, img, draw=True):
        """Detects pose landmarks in the image."""
        # Convert the image to MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
        
        # Detect landmarks
        self.results = self.detector.detect(mp_image)
        
        if self.results.pose_landmarks and draw:
            self._draw_landmarks(img)
            
        return img

    def _draw_landmarks(self, img):
        """Custom drawing logic since mp.solutions.drawing_utils might be missing or different."""
        if not self.results.pose_landmarks:
            return

        h, w, _ = img.shape
        for pose_landmarks in self.results.pose_landmarks:
            for landmark in pose_landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(img, (cx, cy), 5, (0, 255, 0), -1)
            
            # Draw connections (simplified)
            # You can add more complex connection logic here if needed
            pass

    def get_landmarks(self, img):
        """Extracts landmark coordinates into a list compatible with the rest of the app."""
        self.landmarks = []
        if self.results and self.results.pose_landmarks:
            # We take the first person detected
            pose_landmarks = self.results.pose_landmarks[0]
            for id, lm in enumerate(pose_landmarks):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                # Maintaining compatibility: [id, x, y, z, visibility]
                self.landmarks.append([id, cx, cy, lm.z, getattr(lm, 'presence', 0.0)])
        return self.landmarks

    def get_specific_landmarks(self):
        """Returns a dictionary of key landmarks for easy access."""
        if not self.landmarks:
            return None
        
        indices = {
            "left_shoulder": 11, "right_shoulder": 12,
            "left_elbow": 13, "right_elbow": 14,
            "left_wrist": 15, "right_wrist": 16,
            "left_hip": 23, "right_hip": 24,
            "left_knee": 25, "right_knee": 26,
            "left_ankle": 27, "right_ankle": 28
        }
        
        extracted = {}
        for name, idx in indices.items():
            if idx < len(self.landmarks):
                extracted[name] = self.landmarks[idx]
        
        return extracted

if __name__ == "__main__":
    # Test with dummy image
    if not os.path.exists('src/pose_landmarker.task'):
        print("Model file not found. Run download_model.py first.")
    else:
        detector = PoseDetector()
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            
            frame = detector.find_pose(frame)
            landmarks = detector.get_landmarks(frame)
            if landmarks:
                specific = detector.get_specific_landmarks()
                print("Detected left shoulder:", specific.get("left_shoulder"))
                
            cv2.imshow("Pose Detection Test", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
