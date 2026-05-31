import cv2
import os
import pandas as pd
import numpy as np
from pose_detection import PoseDetector

def collect_data(dataset_path, output_csv):
    """
    Processes videos in dataset_path, extracts landmarks, and saves to CSV.
    Expected folder structure:
    dataset/
      Correct/
        video1.mp4, video2.mp4...
      Incorrect/
        video3.mp4, video4.mp4...
    """
    detector = PoseDetector()
    data = []

    # Iterate through 'Correct' and 'Incorrect' subfolders
    for label in ['Correct', 'Incorrect']:
        label_path = os.path.join(dataset_path, label)
        if not os.path.exists(label_path):
            print(f"Warning: Folder {label_path} not found. Skipping.")
            continue

        for video_file in os.listdir(label_path):
            video_path = os.path.join(label_path, video_file)
            cap = cv2.VideoCapture(video_path)
            
            print(f"Processing {video_path}...")
            
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    break
                
                # Detect pose
                detector.find_pose(frame, draw=False)
                landmarks = detector.get_landmarks(frame)
                
                if landmarks:
                    # Flatten landmarks into a single row [x1, y1, z1, v1, x2, y2, z2, v2, ...]
                    row = []
                    for lm in landmarks:
                        row.extend([lm[1], lm[2], lm[3], lm[4]]) # x, y, z, visibility
                    
                    row.append(label) # Add the target label
                    data.append(row)
            
            cap.release()

    # Create DataFrame and save
    if data:
        # Create column names: x0, y0, z0, v0, x1, y1, ...
        num_landmarks = 33
        columns = []
        for i in range(num_landmarks):
            columns.extend([f'x{i}', f'y{i}', f'z{i}', f'v{i}'])
        columns.append('label')
        
        df = pd.DataFrame(data, columns=columns)
        df.to_csv(output_csv, index=False)
        print(f"Data collection complete. Saved {len(df)} frames to {output_csv}")
    else:
        print("No data collected. Check your dataset folder structure.")

if __name__ == "__main__":
    # Ensure you have 'dataset/Correct' and 'dataset/Incorrect' folders with videos
    collect_data('dataset', 'dataset/landmarks_data.csv')
