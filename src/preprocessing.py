import cv2
import numpy as np
import os

def load_image(image_path):
    """Loads an image from a given path."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
    return image

def resize_image(image, width=None, height=None):
    """Resizes an image while maintaining aspect ratio or to specific dimensions."""
    if width is None and height is None:
        return image
    
    (h, w) = image.shape[:2]
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    
    return cv2.resize(image, dim, interpolation=cv2.INTER_AREA)

def normalize_image(image):
    """Normalizes pixel values to [0, 1] range."""
    return image.astype(np.float32) / 255.0

def apply_grayscale(image):
    """Converts image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def apply_gaussian_blur(image, kernel_size=(5, 5)):
    """Applies Gaussian Blur to reduce noise and detail."""
    return cv2.GaussianBlur(image, kernel_size, 0)

def apply_canny_edge_detection(image, low_threshold=50, high_threshold=150):
    """Detects edges using the Canny algorithm."""
    return cv2.Canny(image, low_threshold, high_threshold)

def apply_thresholding(image, threshold_value=127):
    """Applies binary thresholding."""
    _, thresh = cv2.threshold(image, threshold_value, 255, cv2.THRESH_BINARY)
    return thresh

def find_contours(image):
    """Finds contours in a binary image."""
    contours, _ = cv2.find_contours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours

def preprocess_frame(frame, width=640):
    """
    Combines preprocessing steps for a single video frame.
    Note: For MediaPipe Pose, we usually keep the color image, 
    but classical steps are useful for background subtraction or specific feature extraction.
    """
    # 1. Resize
    resized = resize_image(frame, width=width)
    
    # 2. Grayscale (for classical techniques)
    gray = apply_grayscale(resized)
    
    # 3. Gaussian Blur (noise reduction)
    blurred = apply_gaussian_blur(gray)
    
    # 4. Thresholding
    thresh = apply_thresholding(blurred)
    
    # 5. Edges
    edges = apply_canny_edge_detection(blurred)
    
    return {
        "original": resized,
        "gray": gray,
        "blurred": blurred,
        "thresh": thresh,
        "edges": edges
    }

if __name__ == "__main__":
    # Example usage for testing
    test_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(test_img, "Test Frame", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    results = preprocess_frame(test_img)
    print("Preprocessing successful. Keys available:", results.keys())
