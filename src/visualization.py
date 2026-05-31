import cv2

def draw_performance_metrics(img, status, feedback, angles, fps):
    """
    Draws the posture status, feedback, joint angles, and FPS on the image.
    """
    h, w, _ = img.shape

    # 1. Draw Status Box
    color = (0, 255, 0) if status == "Correct" else (0, 0, 255)
    cv2.rectangle(img, (10, 10), (300, 100), (50, 50, 50), -1) # Background box
    cv2.putText(img, f"STATUS: {status}", (20, 45), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # 2. Draw FPS
    cv2.putText(img, f"FPS: {int(fps)}", (20, 85), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # 3. Draw Feedback
    y_offset = 140
    for line in feedback:
        cv2.putText(img, line, (20, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_offset += 25

    # 4. Draw Angles near joints
    # Example: Drawing elbow angle near the elbow joint
    # We need landmarks for this, but for now, we'll list them in a corner
    cv2.rectangle(img, (w-250, 10), (w-10, 120), (50, 50, 50), -1)
    cv2.putText(img, "JOINT ANGLES", (w-230, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    y_angle = 70
    for name, value in angles.items():
        text = f"{name}: {int(value)} deg"
        cv2.putText(img, text, (w-230, y_angle), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_angle += 20

    return img

def draw_joint_angle(img, p1, p2, p3, angle):
    """
    Optional: Draws the angle directly on the joint vertex.
    p1, p2, p3 are [x, y] coordinates. p2 is the vertex.
    """
    cv2.putText(img, str(int(angle)), (p2[0] - 20, p2[1] + 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return img
