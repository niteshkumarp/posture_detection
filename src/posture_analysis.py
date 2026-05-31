import numpy as np
import joblib
import os

def calculate_angle(a, b, c):
    # ... (existing code remains the same)
    a = np.array(a) 
    b = np.array(b) 
    c = np.array(c) 
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0) 
    angle = np.degrees(np.arccos(cosine_angle))
    return angle

class PostureAnalyzer:
    def __init__(self, model_path='src/posture_model.pkl'):
        # 1. Load trained model if available
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            print(f"Loaded trained model from {model_path}")
        else:
            self.model = None
            print("No trained model found. Using rule-based analysis.")

        # 2. Thresholds for rule-based fallback
        self.thresholds = {
            "knee_extension": {"min": 160, "max": 180},
            "elbow_flexion": {"min": 30, "max": 90},
            "spine_straight": {"min": 170, "max": 180}
        }

    def analyze_posture(self, landmarks_dict, raw_landmarks=None):
        """
        Analyzes posture using either the trained ML model or rule-based logic.
        """
        feedback = []
        angles = {}

        if not landmarks_dict:
            return "No person detected", ["Ensure full body is visible"], {}

        # --- A. ML Model Prediction ---
        if self.model and raw_landmarks:
            # Extract only the 12 key joints used during training
            # MediaPipe Indices: 11, 13, 15, 12, 14, 16, 23, 25, 27, 24, 26, 28
            key_indices = [11, 13, 15, 12, 14, 16, 23, 25, 27, 24, 26, 28]
            features = []
            
            try:
                for idx in key_indices:
                    if idx < len(raw_landmarks):
                        lm = raw_landmarks[idx]
                        features.extend([lm[1], lm[2], lm[3], 1.0]) # x, y, z, dummy visibility
                
                if len(features) == 48: # 12 joints * 4 values
                    # Convert to numpy array and reshape to (1, -1)
                    # We use .values if it were a dataframe, but here we just pass a list
                    # To suppress the feature names warning, we can pass as a simple numpy array
                    features_array = np.array(features).reshape(1, -1)
                    prediction = self.model.predict(features_array)[0]
                    status = prediction
                    feedback.append(f"AI Model: {status}")
                else:
                    status = "Processing..."
            except Exception as e:
                print(f"Prediction error: {e}")
                status = "Error"

        # --- B. Rule-Based Analysis (Both Sides with Visibility Check) ---
        def get_valid_angle(p1, p2, p3):
            # Check if all three points have a visibility/presence score > 0.5
            if p1[4] > 0.5 and p2[4] > 0.5 and p3[4] > 0.5:
                return calculate_angle(p1[1:3], p2[1:3], p3[1:3])
            return None

        # Left Side
        l_angle_elbow = get_valid_angle(landmarks_dict["left_shoulder"], landmarks_dict["left_elbow"], landmarks_dict["left_wrist"])
        if l_angle_elbow: angles["L_Elbow"] = l_angle_elbow
        
        l_angle_knee = get_valid_angle(landmarks_dict["left_hip"], landmarks_dict["left_knee"], landmarks_dict["left_ankle"])
        if l_angle_knee: angles["L_Knee"] = l_angle_knee

        # Right Side
        r_angle_elbow = get_valid_angle(landmarks_dict["right_shoulder"], landmarks_dict["right_elbow"], landmarks_dict["right_wrist"])
        if r_angle_elbow: angles["R_Elbow"] = r_angle_elbow

        r_angle_knee = get_valid_angle(landmarks_dict["right_hip"], landmarks_dict["right_knee"], landmarks_dict["right_ankle"])
        if r_angle_knee: angles["R_Knee"] = r_angle_knee

        # Use rules for detailed feedback
        rule_status = "Correct"
        if "L_Knee" in angles and "R_Knee" in angles:
            if angles["L_Knee"] < 160 and angles["R_Knee"] < 160:
                feedback.append("Rule: Straighten your legs more.")
                rule_status = "Incorrect"
        elif "L_Knee" not in angles or "R_Knee" not in angles:
            feedback.append("Lower body not fully visible.")
        
        # If no ML model, use rule status
        if not self.model:
            status = rule_status
            if status == "Correct":
                feedback.append("Keep it up!")

        return status, feedback, angles

if __name__ == "__main__":
    # Test angle calculation
    p1 = [0, 1]
    p2 = [0, 0]
    p3 = [1, 0]
    print(f"Angle (expected 90): {calculate_angle(p1, p2, p3)}")
