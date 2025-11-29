"""
Model Training Script for FER-2013 Dataset
This script trains a CNN model on the FER-2013 dataset
"""

import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os


class EmotionModelTrainer:
    def __init__(self, data_path='fer2013.csv'):
        """
        Initialize model trainer
        
        Args:
            data_path (str): Path to FER-2013 CSV file
        """
        self.data_path = data_path
        self.img_size = (48, 48)
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.num_classes = len(self.emotions)
        
        self.model = None
        self.history = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
    
    def load_fer2013_data(self):
        """
        Load and preprocess FER-2013 dataset
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print("[INFO] Loading FER-2013 dataset...")
        
        try:
            # Load CSV file
            df = pd.read_csv(self.data_path)
            
            # Extract pixels and labels
            pixels = df['pixels'].tolist()
            emotions = df['emotion'].tolist()
            
            # Convert pixels to numpy arrays
            X = []
            for pixel_sequence in pixels:
                face = [int(pixel) for pixel in pixel_sequence.split(' ')]
                face = np.asarray(face).reshape(48, 48)
                X.append(face)
            
            X = np.array(X)
            y = np.array(emotions)
            
            # Normalize pixel values
            X = X / 255.0
            
            # Reshape for CNN input (samples, height, width, channels)
            X = X.reshape(-1, 48, 48, 1)
            
            # One-hot encode labels
            y = keras.utils.to_categorical(y, self.num_classes)
            
            # Split data
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            print(f"[SUCCESS] Dataset loaded")
            print(f"Training samples: {len(self.X_train)}")
            print(f"Testing samples: {len(self.X_test)}")
            
            return self.X_train, self.X_test, self.y_train, self.y_test
        
        except FileNotFoundError:
            print(f"[ERROR] Dataset file not found: {self.data_path}")
            print("[INFO] Download FER-2013 from: https://www.kaggle.com/datasets/msambare/fer2013")
            return None, None, None, None
    
    def build_model(self):
        """
        Build CNN model for emotion recognition
        
        Returns:
            keras.Model: Compiled model
        """
        print("[INFO] Building model...")
        
        model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output Layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        print("[SUCCESS] Model built")
        model.summary()
        
        return model
    
    def train(self, epochs=50, batch_size=64):
        """
        Train the model
        
        Args:
            epochs (int): Number of training epochs
            batch_size (int): Batch size
        """
        if self.model is None:
            print("[ERROR] Model not built. Call build_model() first")
            return
        
        if self.X_train is None:
            print("[ERROR] Data not loaded. Call load_fer2013_data() first")
            return
        
        print(f"[INFO] Training model for {epochs} epochs...")
        
        # Data augmentation
        datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001
            ),
            keras.callbacks.ModelCheckpoint(
                'models/emotion_model_best.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            datagen.flow(self.X_train, self.y_train, batch_size=batch_size),
            validation_data=(self.X_test, self.y_test),
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        print("[SUCCESS] Training completed")
    
    def evaluate(self):
        """Evaluate model on test set"""
        if self.model is None or self.X_test is None:
            print("[ERROR] Model or test data not available")
            return
        
        print("[INFO] Evaluating model...")
        test_loss, test_accuracy = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        return test_loss, test_accuracy
    
    def save_model(self, filepath='models/emotion_model.h5'):
        """Save trained model"""
        if self.model is None:
            print("[ERROR] No model to save")
            return
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"[SUCCESS] Model saved to {filepath}")
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("[ERROR] No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Train Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Val Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Train Loss')
        ax2.plot(self.history.history['val_loss'], label='Val Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('results/training_history.png')
        print("[SUCCESS] Training history plot saved")
        plt.show()


def main():
    """Main training function"""
    # Initialize trainer
    trainer = EmotionModelTrainer(data_path='fer2013.csv')
    
    # Load data
    X_train, X_test, y_train, y_test = trainer.load_fer2013_data()
    
    if X_train is not None:
        # Build model
        trainer.build_model()
        
        # Train model
        trainer.train(epochs=50, batch_size=64)
        
        # Evaluate model
        trainer.evaluate()
        
        # Save model
        trainer.save_model()
        
        # Plot training history
        trainer.plot_training_history()


if __name__ == "__main__":
    main()
