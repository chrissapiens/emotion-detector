"""
Notification Manager - Shows on-screen notifications for specific emotions
"""

import time
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import NOTIFICATION_MESSAGES, NOTIFICATION_TRIGGERS


class NotificationManager:
    def __init__(self):
        """Initialize notification manager"""
        self.last_notification_time = {}
        self.notification_count = {}
        self.currently_displaying = None  # Track which emotion is currently showing
        
        # Initialize tracking for each emotion
        for emotion in NOTIFICATION_MESSAGES.keys():
            self.last_notification_time[emotion] = 0
            self.notification_count[emotion] = 0
    
    def should_notify(self, emotion):
        """
        Check if notification should be shown for this emotion
        
        Args:
            emotion (str): Detected emotion
            
        Returns:
            bool: True if notification should be shown
        """
        # Only notify for trigger emotions
        if emotion not in NOTIFICATION_TRIGGERS:
            return False
        
        # Check if there's already an active notification
        current_time = time.time()
        
        # If we're currently displaying a notification, don't trigger a new one
        if self.currently_displaying:
            last_time = self.last_notification_time.get(self.currently_displaying, 0)
            time_since = current_time - last_time
            if time_since < 10:  # Still displaying
                return False
        
        # Check if this specific emotion was recently shown
        last_time = self.last_notification_time.get(emotion, 0)
        time_since = current_time - last_time
        
        # Allow new notification if 10 seconds have passed
        return time_since >= 10
    
    def show_notification(self, emotion):
        """
        Trigger notification for detected emotion
        
        Args:
            emotion (str): Detected emotion
            
        Returns:
            bool: True if new notification was triggered
        """
        if self.should_notify(emotion):
            message = NOTIFICATION_MESSAGES.get(emotion, "")
            
            # Print to terminal
            print(f"\n[NOTIFICATION TRIGGERED] {emotion}: {message}\n")
            
            # Update tracking - THIS STARTS THE COUNTDOWN
            self.last_notification_time[emotion] = time.time()
            self.notification_count[emotion] += 1
            self.currently_displaying = emotion
            
            return True
        
        return False
    
    def get_active_notification(self, emotion):
        """
        Check if there's an active notification to display
        Shows notification for 10 seconds after trigger
        
        Args:
            emotion (str): Current emotion
            
        Returns:
            tuple: (should_show, message, emotion_that_triggered, time_remaining)
        """
        current_time = time.time()
        
        # Check ALL trigger emotions to see if any have an active notification
        for trigger_emotion in NOTIFICATION_TRIGGERS:
            last_time = self.last_notification_time.get(trigger_emotion, 0)
            
            # Skip if never triggered
            if last_time == 0:
                continue
            
            time_since_notification = current_time - last_time
            
            # If this emotion was triggered in the last 10 seconds, show its notification
            if time_since_notification < 10:
                message = NOTIFICATION_MESSAGES.get(trigger_emotion, "")
                time_remaining = 10 - time_since_notification
                return (True, message, trigger_emotion, time_remaining)
        
        # No active notification
        self.currently_displaying = None
        return (False, "", "", 0)
    
    def get_statistics(self):
        """
        Get notification statistics
        
        Returns:
            dict: Statistics about notifications sent
        """
        return {
            'total_notifications': sum(self.notification_count.values()),
            'notifications_by_emotion': self.notification_count.copy()
        }
    
    def reset_statistics(self):
        """Reset all notification tracking"""
        for emotion in NOTIFICATION_MESSAGES.keys():
            self.last_notification_time[emotion] = 0
            self.notification_count[emotion] = 0
        self.currently_displaying = None