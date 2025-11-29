"""
Configuration file for Emotion Detection System
"""

# Emotion labels from FER-2013 dataset
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Model settings
MODEL_INPUT_SIZE = (48, 48)  # FER-2013 uses 48x48 grayscale images
MODEL_PATH = '../models/emotion_model.h5'

# Face detection settings
FACE_CASCADE_PATH = 'haarcascades/haarcascade_frontalface_default.xml'
SCALE_FACTOR = 1.3
MIN_NEIGHBORS = 5

# Notification settings
NOTIFICATION_COOLDOWN = 0  # No cooldown - immediate notifications
NOTIFICATION_MESSAGES = {
    'Angry': "You seem angry. Take a deep breath and count to 10.",
    'Sad': "Feeling down? Consider taking a 5 minute break.",
    'Surprise': "Something surprised you! Stay focused.",
}

# Emotions that should trigger supportive notifications
NOTIFICATION_TRIGGERS = ['Angry', 'Sad', 'Surprise']

# Camera settings
CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Display settings
FONT = None  # Will be set to cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.9
FONT_COLOR = (0, 255, 0)
FONT_THICKNESS = 2
BBOX_COLOR = (255, 0, 0)
BBOX_THICKNESS = 2
