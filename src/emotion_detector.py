"""
Emotion Detection Module using OpenCV and TensorFlow
"""

import cv2
import numpy as np
from tensorflow import keras
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    EMOTIONS, MODEL_INPUT_SIZE, MODEL_PATH, FACE_CASCADE_PATH,
    SCALE_FACTOR, MIN_NEIGHBORS, BBOX_COLOR, BBOX_THICKNESS,
    FONT_COLOR, FONT_THICKNESS
)


class EmotionDetector:
    def __init__(self, model_path=MODEL_PATH, face_cascade_path=FACE_CASCADE_PATH):
        """
        Initialize emotion detector
        
        Args:
            model_path (str): Path to trained emotion model
            face_cascade_path (str): Path to Haar Cascade XML
        """
        self.emotions = EMOTIONS
        self.model_input_size = MODEL_INPUT_SIZE
        
        # Load pre-trained emotion detection model
        try:
            self.model = keras.models.load_model(model_path)
            print(f"[SUCCESS] Model loaded from {model_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            print("[INFO] Please ensure you have a trained model or download one")
            self.model = None
        
        # Load Haar Cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        
        if self.face_cascade.empty():
            # Try OpenCV's built-in cascade
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            if not self.face_cascade.empty():
                print("[SUCCESS] Using OpenCV built-in Haar Cascade")
        
        # Emotion tracking
        self.current_emotion = None
        self.emotion_confidence = 0.0
        self.emotion_history = []
        self.max_history = 10
    
    def detect_faces(self, frame):
        """
        Detect faces in frame using Haar Cascade
        
        Args:
            frame (numpy.ndarray): Input frame
            
        Returns:
            list: List of face rectangles (x, y, w, h)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_NEIGHBORS,
            minSize=(30, 30)
        )
        return faces
    
    def preprocess_face(self, face_img):
        """
        Preprocess face image for model input
        
        Args:
            face_img (numpy.ndarray): Face ROI
            
        Returns:
            numpy.ndarray: Preprocessed face
        """
        # Convert to grayscale
        gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        
        # Resize to model input size
        resized_face = cv2.resize(gray_face, self.model_input_size)
        
        # Normalize pixel values
        normalized_face = resized_face / 255.0
        
        # Reshape for model input (batch_size, height, width, channels)
        preprocessed_face = normalized_face.reshape(1, *self.model_input_size, 1)
        
        return preprocessed_face
    
    def predict_emotion(self, face_img):
        """
        Predict emotion from face image
        
        Args:
            face_img (numpy.ndarray): Face ROI
            
        Returns:
            tuple: (emotion_label, confidence)
        """
        if self.model is None:
            return "Unknown", 0.0
        
        try:
            # Preprocess face
            preprocessed_face = self.preprocess_face(face_img)
            
            # Predict emotion
            predictions = self.model.predict(preprocessed_face, verbose=0)
            
            # Get emotion with highest probability
            emotion_idx = np.argmax(predictions[0])
            confidence = predictions[0][emotion_idx]
            emotion = self.emotions[emotion_idx]
            
            # Update tracking
            self.current_emotion = emotion
            self.emotion_confidence = float(confidence)
            self.emotion_history.append(emotion)
            
            # Keep history limited
            if len(self.emotion_history) > self.max_history:
                self.emotion_history.pop(0)
            
            return emotion, confidence
        
        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            return "Unknown", 0.0
    
    def get_dominant_emotion(self):
        """
        Get most frequent emotion from recent history
        
        Returns:
            str: Most common recent emotion
        """
        if not self.emotion_history:
            return None
        
        # Count occurrences
        emotion_counts = {}
        for emotion in self.emotion_history:
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        # Return most common
        return max(emotion_counts, key=emotion_counts.get)
    
    def draw_results(self, frame, faces):
        """
        Draw bounding boxes and emotion labels on frame
        
        Args:
            frame (numpy.ndarray): Input frame
            faces (list): List of detected faces
            
        Returns:
            numpy.ndarray: Annotated frame
        """
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), BBOX_COLOR, BBOX_THICKNESS)
            
            # Extract face ROI
            face_roi = frame[y:y+h, x:x+w]
            
            # Predict emotion
            emotion, confidence = self.predict_emotion(face_roi)
            
            # Draw emotion label
            label = f"{emotion}: {confidence:.2f}"
            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                FONT_COLOR,
                FONT_THICKNESS
            )
        
        return frame
    
    def get_statistics(self):
        """
        Get detection statistics
        
        Returns:
            dict: Statistics about detections
        """
        return {
            'current_emotion': self.current_emotion,
            'confidence': self.emotion_confidence,
            'emotion_history': self.emotion_history.copy(),
            'dominant_emotion': self.get_dominant_emotion()
        }
