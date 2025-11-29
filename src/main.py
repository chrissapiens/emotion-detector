"""
Main Application - Emotion Detection System
"""

import cv2
import sys
import os
import time

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotion_detector import EmotionDetector
from notification_manager import NotificationManager
from utils.config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT


class EmotionDetectionApp:
    def __init__(self):
        """Initialize the emotion detection application"""
        print("="*60)
        print("EMOTION DETECTION SYSTEM")
        print("="*60)
        
        # Initialize components
        self.detector = EmotionDetector()
        self.notifier = NotificationManager()
        
        # Initialize camera
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        # Check camera
        if not self.cap.isOpened():
            print("[ERROR] Could not open camera")
            sys.exit(1)
        
        print("[SUCCESS] Camera initialized")
        print(f"[INFO] Press 'q' to quit")
        print(f"[INFO] Press 's' to show statistics")
        print(f"[INFO] Press 'r' to reset statistics")
        print("="*60)
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
    
    def calculate_fps(self):
        """Calculate current FPS"""
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        
        if elapsed_time > 1.0:
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = time.time()
    
    def display_info(self, frame):
        """
        Display information overlay on frame
        
        Args:
            frame (numpy.ndarray): Input frame
        """
        height, width = frame.shape[:2]
        
        # Display FPS
        cv2.putText(
            frame,
            f"FPS: {self.fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        
        # Display current emotion
        stats = self.detector.get_statistics()
        if stats['current_emotion']:
            emotion_text = f"Emotion: {stats['current_emotion']}"
            cv2.putText(
                frame,
                emotion_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
        
        # Check for active notification (independent of current emotion)
        should_show, message, triggered_emotion, time_left = self.notifier.get_active_notification(
            stats.get('current_emotion', 'Neutral')
        )
        
        if should_show and message:
            # Create semi-transparent overlay for notification
            overlay = frame.copy()
            
            # Notification box dimensions
            box_height = 140
            box_width = width - 40
            box_x = 20
            box_y = height - box_height - 20
            
            # Draw notification box
            cv2.rectangle(
                overlay,
                (box_x, box_y),
                (box_x + box_width, box_y + box_height),
                (50, 50, 50),  # Dark gray
                -1  # Filled
            )
            
            # Blend with original frame for transparency
            alpha = 0.85
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            
            # Draw border
            cv2.rectangle(
                frame,
                (box_x, box_y),
                (box_x + box_width, box_y + box_height),
                (0, 255, 255),  # Yellow border
                3
            )
            
            # Title with countdown
            title = f"ALERT: {triggered_emotion} Detected"
            cv2.putText(
                frame,
                title,
                (box_x + 15, box_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )
            
            # Countdown timer
            countdown = f"({int(time_left)}s)"
            cv2.putText(
                frame,
                countdown,
                (box_x + box_width - 80, box_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )
            
            # Message (word wrap)
            words = message.split()
            lines = []
            current_line = ""
            
            for word in words:
                test_line = current_line + " " + word if current_line else word
                if len(test_line) < 50:  # Approximate character limit
                    current_line = test_line
                else:
                    lines.append(current_line)
                    current_line = word
            
            if current_line:
                lines.append(current_line)
            
            # Draw message lines
            y_offset = box_y + 65
            for line in lines[:2]:  # Max 2 lines
                cv2.putText(
                    frame,
                    line,
                    (box_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1
                )
                y_offset += 30
            
            # Progress bar showing time remaining
            bar_width = box_width - 30
            bar_height = 8
            bar_x = box_x + 15
            bar_y = box_y + box_height - 25
            
            # Background bar
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_width, bar_y + bar_height),
                (100, 100, 100),
                -1
            )
            
            # Filled portion (yellow)
            fill_width = int(bar_width * (time_left / 10))
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + fill_width, bar_y + bar_height),
                (0, 255, 255),
                -1
            )
    
    def print_statistics(self):
        """Print system statistics to console"""
        print("\n" + "="*60)
        print("STATISTICS")
        print("="*60)
        
        # Detector statistics
        detector_stats = self.detector.get_statistics()
        print(f"Current Emotion: {detector_stats['current_emotion']}")
        print(f"Confidence: {detector_stats['confidence']:.2%}")
        print(f"Dominant Emotion: {detector_stats['dominant_emotion']}")
        print(f"Recent History: {', '.join(detector_stats['emotion_history'][-5:])}")
        
        # Notification statistics
        notifier_stats = self.notifier.get_statistics()
        print(f"\nTotal Notifications: {notifier_stats['total_notifications']}")
        if notifier_stats['total_notifications'] > 0:
            print("Notifications by Emotion:")
            for emotion, count in notifier_stats['notifications_by_emotion'].items():
                if count > 0:
                    print(f"  {emotion}: {count}")
        else:
            print("No notifications triggered yet.")
        
        print("="*60 + "\n")
    
    def reset_statistics(self):
        """Reset all statistics"""
        self.notifier.reset_statistics()
        self.detector.emotion_history = []
        print("[INFO] Statistics reset")
    
    def run(self):
        """Main application loop"""
        try:
            while True:
                # Read frame from camera
                ret, frame = self.cap.read()
                
                if not ret:
                    print("[ERROR] Failed to read frame")
                    break
                
                # Flips camera horizontally
                frame = cv2.flip(frame, 1)

                # Detect faces
                faces = self.detector.detect_faces(frame)
                
                # Draw results
                frame = self.detector.draw_results(frame, faces)
                
                # Check for notifications
                stats = self.detector.get_statistics()
                if stats['current_emotion']:
                    # Check if we should trigger a new notification
                    if self.notifier.should_notify(stats['current_emotion']):
                        notification_msg = self.notifier.show_notification(stats['current_emotion'])
                
                # Display information overlay
                self.display_info(frame)
                
                # Calculate FPS
                self.calculate_fps()
                
                # Display frame
                cv2.imshow('Emotion Detection System', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("[INFO] Quitting application...")
                    break
                elif key == ord('s'):
                    self.print_statistics()
                elif key == ord('r'):
                    self.reset_statistics()
        
        except KeyboardInterrupt:
            print("\n[INFO] Application interrupted by user")
        
        finally:
            # Cleanup
            self.cleanup()
    
    def cleanup(self):
        """Release resources"""
        print("\n[INFO] Cleaning up...")
        
        # Print final statistics
        self.print_statistics()
        
        # Release camera
        self.cap.release()
        
        # Close windows
        cv2.destroyAllWindows()
        
        print("[SUCCESS] Application closed successfully")


def main():
    """Entry point"""
    app = EmotionDetectionApp()
    app.run()


if __name__ == "__main__":
    main()
