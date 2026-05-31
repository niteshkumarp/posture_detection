import cv2
import time
from preprocessing import preprocess_frame
from pose_detection import PoseDetector
from posture_analysis import PostureAnalyzer
from visualization import draw_performance_metrics

def main():
    # 1. Initialize Modules
    detector = PoseDetector(min_detection_confidence=0.7, min_tracking_confidence=0.7)
    analyzer = PostureAnalyzer()
    
    # 2. Video Source
    # Automatically try multiple camera indices (0, 1, 2)
    cap = None
    for index in [0, 1, 2]:
        print(f"Attempting to open camera index: {index}")
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            print(f"Successfully connected to camera index: {index}")
            break
        cap.release()
    
    if cap is None or not cap.isOpened():
        print("Error: Could not open any video source. Please ensure iVCam is running and connected.")
        return

    # For FPS calculation
    prev_time = 0
    
    print("System Starting... Press 'q' to quit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Finished processing video or lost connection.")
            break

        # 3. Preprocessing (Classical CV)
        # Note: We use the original frame for MediaPipe but can use preprocessed data if needed
        preprocessed = preprocess_frame(frame)
        display_frame = preprocessed["original"]

        # 4. Pose Detection
        display_frame = detector.find_pose(display_frame, draw=True)
        landmarks_list = detector.get_landmarks(display_frame)
        specific_landmarks = detector.get_specific_landmarks()

        # 5. Posture Analysis
        if specific_landmarks:
            status, feedback, angles = analyzer.analyze_posture(specific_landmarks, landmarks_list)
        else:
            status, feedback, angles = "Waiting...", ["Ensure full body is visible"], {}

        # 6. Performance Metrics (FPS)
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        # 7. Visualization
        display_frame = draw_performance_metrics(display_frame, status, feedback, angles, fps)

        # 8. Show Result
        cv2.imshow("Physiotherapy Posture Monitoring", display_frame)
        
        # Optional: Show classical CV processing steps
        # cv2.imshow("Canny Edges", preprocessed["edges"])

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
