"""
Real-time Classification using Camera
Controls:
- Press 'k' to switch to k-NN model
- Press 's' to switch to SVM model
- Press 'c' to switch camera source
- Press 'q' to quit
"""

import cv2
import numpy as np
import joblib
import os
import sys
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# =============================================================================
# CONFIGURATION
# =============================================================================

MODEL_PATH = "/Users/abdelhaleemosama/Desktop/Semester 7/Machine Learning/Project/ML"
CLASS_NAMES = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash', 'unknown']

# Confidence and blur thresholds for Unknown class
CONFIDENCE_THRESHOLD = 0.50  # Below this, classify as unknown (lowered for stability)
BLUR_THRESHOLD = 50.0        # Laplacian variance below this = blurred (lowered for stability)

# Temporal smoothing parameters
SMOOTHING_WINDOW = 10        # Number of frames to average
HYSTERESIS_THRESHOLD = 0.7   # Fraction of frames needed to change prediction

# Camera sources to try (in order)
CAMERA_SOURCES = [
    0,      # Built-in webcam
    1,      # External camera / iPhone Continuity Camera
    2,      # Additional camera
]

# Color scheme for each class (BGR format for OpenCV)
CLASS_COLORS = {
    'glass': (255, 200, 0),      # Cyan
    'paper': (255, 255, 255),    # White
    'cardboard': (0, 165, 255),  # Orange
    'plastic': (0, 255, 0),      # Green
    'metal': (128, 128, 128),    # Gray
    'trash': (0, 0, 255),        # Red
    'unknown': (128, 0, 128)     # Purple
}

# =============================================================================
# LOAD MODELS AND FEATURE EXTRACTOR
# =============================================================================

print("=" * 60)
print("LOADING MODELS...")
print("=" * 60)

# Load trained models
knn_model = joblib.load(os.path.join(MODEL_PATH, 'knn_model.pkl'))
svm_model = joblib.load(os.path.join(MODEL_PATH, 'svm_model.pkl'))
scaler = joblib.load(os.path.join(MODEL_PATH, 'scaler.pkl'))

print("✓ k-NN model loaded")
print("✓ SVM model loaded")
print("✓ Scaler loaded")

# Load feature extractor (same as training)
print("\nLoading EfficientNetB0 feature extractor...")
feature_extractor = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    pooling='avg',
    input_shape=(224, 224, 3)
)
print("✓ Feature extractor ready")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

class PredictionStabilizer:
    """Stabilize predictions using temporal smoothing"""
    def __init__(self, window_size=10, hysteresis=0.7):
        self.window_size = window_size
        self.hysteresis = hysteresis
        self.prediction_history = []
        self.confidence_history = []
        self.current_stable_class = None
        
    def add_prediction(self, class_idx, confidence):
        """Add new prediction and return stabilized result"""
        # Add to history
        self.prediction_history.append(class_idx)
        self.confidence_history.append(confidence)
        
        # Keep only recent history
        if len(self.prediction_history) > self.window_size:
            self.prediction_history.pop(0)
            self.confidence_history.pop(0)
        
        # Calculate most common prediction in window
        if len(self.prediction_history) > 0:
            # Count occurrences of each class
            class_counts = {}
            for pred in self.prediction_history:
                class_counts[pred] = class_counts.get(pred, 0) + 1
            
            # Find most common class
            most_common_class = max(class_counts, key=class_counts.get)
            most_common_count = class_counts[most_common_class]
            
            # Calculate fraction of window
            fraction = most_common_count / len(self.prediction_history)
            
            # Only change stable class if hysteresis threshold is met
            if self.current_stable_class is None:
                self.current_stable_class = most_common_class
            elif fraction >= self.hysteresis:
                self.current_stable_class = most_common_class
            
            # Average confidence for stable class
            stable_confidences = [conf for pred, conf in zip(self.prediction_history, self.confidence_history) 
                                 if pred == self.current_stable_class]
            avg_confidence = np.mean(stable_confidences) if stable_confidences else confidence
            
            return self.current_stable_class, avg_confidence
        
        return class_idx, confidence
    
    def reset(self):
        """Reset the stabilizer"""
        self.prediction_history = []
        self.confidence_history = []
        self.current_stable_class = None

def detect_blur(frame):
    """Detect if image is blurred using Laplacian variance"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var

def extract_features(frame):
    """Extract CNN features from a single frame"""
    # Resize to 224x224
    img = cv2.resize(frame, (224, 224))
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert to array and preprocess
    img_array = img_to_array(img_rgb)
    img_array = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_array)
    
    # Extract features
    features = feature_extractor.predict(img_preprocessed, verbose=0)
    
    return features[0]  # Return 1D feature vector

def predict_class(features, model, scaler, blur_score):
    """Predict class from features with unknown detection"""
    # Check if image is too blurred (only if very blurry)
    if blur_score < BLUR_THRESHOLD:
        return 6, min(0.5, blur_score / BLUR_THRESHOLD)  # Return unknown class (index 6) with low confidence
    
    # Scale features
    features_scaled = scaler.transform(features.reshape(1, -1))
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    
    # Calculate confidence based on model type
    if hasattr(model, 'predict_proba'):
        # SVM with probability=True
        probabilities = model.predict_proba(features_scaled)[0]
        confidence = probabilities[prediction]
    elif hasattr(model, 'kneighbors'):
        # k-NN: use distance-based confidence
        distances, indices = model.kneighbors(features_scaled)
        
        # Get average distance to k nearest neighbors
        avg_distance = np.mean(distances[0])
        
        # Normalize to 0-1 range (closer = higher confidence)
        # Use exponential decay: confidence = e^(-distance)
        confidence = np.exp(-avg_distance / 10.0)
        
        # Check class consistency among neighbors
        neighbor_labels = model._y[indices[0]]
        class_consistency = np.sum(neighbor_labels == prediction) / len(neighbor_labels)
        
        # Combine distance and consistency
        confidence = confidence * (0.5 + 0.5 * class_consistency)
    else:
        # SVM without probability (decision function based)
        if hasattr(model, 'decision_function'):
            decision_values = model.decision_function(features_scaled)[0]
            # For multi-class, get margin (difference between top 2 classes)
            if len(decision_values) > 1:
                sorted_values = np.sort(decision_values)[::-1]
                margin = sorted_values[0] - sorted_values[1]
                # Normalize margin to confidence (0-1)
                confidence = min(1.0, margin / 2.0)
            else:
                # Binary classification
                confidence = 1 / (1 + np.exp(-decision_values[0]))
        else:
            confidence = 0.7  # Default moderate confidence
    
    # Check if confidence is too low → classify as unknown
    if confidence < CONFIDENCE_THRESHOLD:
        return 6, confidence  # Return unknown class
    
    return prediction, confidence

def draw_prediction(frame, class_idx, confidence, model_name, fps, blur_score):
    """Draw prediction info on frame"""
    class_name = CLASS_NAMES[class_idx]
    color = CLASS_COLORS[class_name]
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    height, width = frame.shape[:2]
    
    # Draw top bar
    cv2.rectangle(overlay, (0, 0), (width, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Draw prediction
    text = f"Class: {class_name.upper()}"
    cv2.putText(frame, text, (20, 40), 
                cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
    
    # Draw confidence
    conf_text = f"Confidence: {confidence*100:.1f}%"
    cv2.putText(frame, conf_text, (20, 75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Draw model name
    model_text = f"Model: {model_name}"
    cv2.putText(frame, model_text, (20, 105), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    # Draw blur score (for debugging)
    blur_text = f"Blur: {blur_score:.1f}" + (" (LOW)" if blur_score < BLUR_THRESHOLD else "")
    blur_color = (0, 0, 255) if blur_score < BLUR_THRESHOLD else (0, 255, 0)
    cv2.putText(frame, blur_text, (width - 200, 75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, blur_color, 2)
    
    # Draw FPS
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(frame, fps_text, (width - 120, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Draw colored border
    border_thickness = 8
    cv2.rectangle(frame, (0, 0), (width-1, height-1), color, border_thickness)
    
    # Draw controls info at bottom
    controls = "Controls: [K] k-NN  [S] SVM  [C] Camera  [Q] Quit"
    cv2.putText(frame, controls, (20, height - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    return frame

# =============================================================================
# CAMERA UTILITIES
# =============================================================================

def try_open_camera(camera_id):
    """Try to open a camera with given ID"""
    print(f"Trying camera {camera_id}...", end=" ")
    cap = cv2.VideoCapture(camera_id)
    
    if cap.isOpened():
        # Test if we can actually read a frame
        ret, _ = cap.read()
        if ret:
            print("✓ Success!")
            return cap
        else:
            print("✗ Cannot read frames")
            cap.release()
    else:
        print("✗ Cannot open")
    
    return None

def find_available_camera():
    """Find first available camera"""
    print("\nSearching for available cameras...")
    
    for camera_id in CAMERA_SOURCES:
        cap = try_open_camera(camera_id)
        if cap is not None:
            return cap, camera_id
    
    return None, None

def print_camera_instructions():
    """Print instructions for fixing camera issues"""
    print("\n" + "=" * 70)
    print("⚠️  CAMERA ACCESS ISSUE - SOLUTIONS:")
    print("=" * 70)
    print("\n📱 Option 1: Grant Camera Permissions (macOS)")
    print("   1. Open System Settings → Privacy & Security → Camera")
    print("   2. Enable camera access for 'Terminal' or your Python app")
    print("   3. Restart this script")
    
    print("\n📱 Option 2: Use iPhone as Camera (Continuity Camera)")
    print("   1. Connect iPhone to same WiFi as Mac")
    print("   2. Enable WiFi & Bluetooth on both devices")
    print("   3. iPhone will appear as camera option automatically")
    print("   4. Run script again and it should detect iPhone")
    
    print("\n📱 Option 3: Use iPhone via IP Camera App")
    print("   1. Install 'EpocCam' or 'iVCam' on iPhone")
    print("   2. Install companion software on Mac")
    print("   3. Connect and iPhone appears as webcam")
    
    print("\n📱 Option 4: Use IP Camera URL")
    print("   1. Install 'IP Webcam' app on iPhone")
    print("   2. Start server in app (shows URL like http://192.168.1.5:8080)")
    print("   3. Edit script to use: cap = cv2.VideoCapture('http://YOUR_IP:8080/video')")
    
    print("\n💡 Quick Fix:")
    print("   Run from Finder instead of Terminal:")
    print("   1. Right-click live_inference.py → Open With → Python")
    print("   2. Or create a .command file to run with double-click")
    print("=" * 70 + "\n")

# =============================================================================
# MAIN INFERENCE LOOP
# =============================================================================

def main():
    print("\n" + "=" * 60)
    print("STARTING CAMERA INFERENCE")
    print("=" * 60)
    print("\nControls:")
    print("  K - Switch to k-NN model")
    print("  S - Switch to SVM model")
    print("  C - Switch camera source")
    print("  Q - Quit")
    print("\n" + "=" * 60)
    
    # Try to find an available camera
    cap, camera_id = find_available_camera()
    
    if cap is None:
        print("\n✗ ERROR: No camera available!")
        print_camera_instructions()
        return
    
    print(f"\n✓ Using camera {camera_id}")
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Initial model selection
    current_model = svm_model
    model_name = "SVM"
    
    # FPS calculation
    fps = 0
    frame_count = 0
    import time
    start_time = time.time()
    
    # Initialize prediction stabilizer
    stabilizer = PredictionStabilizer(window_size=SMOOTHING_WINDOW, hysteresis=HYSTERESIS_THRESHOLD)
    
    print("✓ Camera started successfully!")
    print("Point camera at waste objects to classify them...")
    
    current_camera_idx = 0  # Index in CAMERA_SOURCES list
    
    while True:
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to capture frame")
            break
        
        # Detect blur
        blur_score = detect_blur(frame)
        
        # Extract features and predict
        features = extract_features(frame)
        raw_class_idx, raw_confidence = predict_class(features, current_model, scaler, blur_score)
        
        # Stabilize prediction using temporal smoothing
        class_idx, confidence = stabilizer.add_prediction(raw_class_idx, raw_confidence)
        
        # Calculate FPS
        frame_count += 1
        if frame_count % 10 == 0:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
        
        # Draw prediction on frame
        frame = draw_prediction(frame, class_idx, confidence, model_name, fps, blur_score)
        
        # Display
        cv2.imshow('Waste Classification - Live Inference', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == ord('Q'):
            print("\nQuitting...")
            break
        elif key == ord('k') or key == ord('K'):
            current_model = knn_model
            model_name = "k-NN"
            stabilizer.reset()  # Reset stabilizer when changing models
            print("Switched to k-NN model")
        elif key == ord('s') or key == ord('S'):
            current_model = svm_model
            model_name = "SVM"
            stabilizer.reset()  # Reset stabilizer when changing models
            print("Switched to SVM model")
        elif key == ord('c') or key == ord('C'):
            print("\nSwitching camera...")
            cap.release()
            
            # Try next camera
            current_camera_idx = (current_camera_idx + 1) % len(CAMERA_SOURCES)
            new_camera_id = CAMERA_SOURCES[current_camera_idx]
            
            cap = try_open_camera(new_camera_id)
            if cap is None:
                print(f"Cannot open camera {new_camera_id}, searching...")
                cap, camera_id = find_available_camera()
                if cap is None:
                    print("No cameras available!")
                    break
            else:
                camera_id = new_camera_id
            
            # Reset FPS counter and stabilizer
            frame_count = 0
            start_time = time.time()
            stabilizer.reset()
            
            print(f"Now using camera {camera_id}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\n✓ Camera inference stopped")

# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✓ Stopped by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
