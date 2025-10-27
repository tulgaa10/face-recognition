import os
import numpy as np
import pickle
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

class FaceAttributeModel:
    """
    Multi-task learning model for age, gender, and race prediction
    """
    
    def __init__(self, input_shape=(128, 128, 3)):
        """
        Initialize model builder
        
        Args:
            input_shape: Shape of input images (height, width, channels)
        """
        self.input_shape = input_shape
        self.model = None
        self.history = None
        
    def build_shared_layers(self, inputs):
        """
        Build shared convolutional layers (feature extractor)
        These layers learn features useful for all tasks
        
        Args:
            inputs: Input layer
            
        Returns:
            Output of shared layers
        """
        # Block 1
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 2
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 3
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 4
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Flatten for fully connected layers
        x = layers.Flatten()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        return x
    
    def build_multi_task_model(self, num_races=5):
        """
        Build multi-task model with three output heads:
        1. Age prediction (regression)
        2. Gender classification (binary)
        3. Race classification (multi-class)
        
        Args:
            num_races: Number of race categories
            
        Returns:
            Compiled Keras model
        """
        print("Building multi-task model...")
        
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # Shared feature extraction layers
        shared_features = self.build_shared_layers(inputs)
        
        # Age prediction head (regression)
        age_branch = layers.Dense(128, activation='relu', name='age_dense1')(shared_features)
        age_branch = layers.Dropout(0.3)(age_branch)
        age_output = layers.Dense(1, activation='linear', name='age_output')(age_branch)
        
        # Gender classification head (binary)
        gender_branch = layers.Dense(128, activation='relu', name='gender_dense1')(shared_features)
        gender_branch = layers.Dropout(0.3)(gender_branch)
        gender_output = layers.Dense(2, activation='softmax', name='gender_output')(gender_branch)
        
        # Race classification head (multi-class)
        race_branch = layers.Dense(128, activation='relu', name='race_dense1')(shared_features)
        race_branch = layers.Dropout(0.3)(race_branch)
        race_output = layers.Dense(num_races, activation='softmax', name='race_output')(race_branch)
        
        # Create model with multiple outputs
        model = models.Model(
            inputs=inputs,
            outputs=[age_output, gender_output, race_output],
            name='FaceAttributeModel'
        )
        
        # Compile model with different loss functions for each task
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={
                'age_output': 'mae',  # Mean Absolute Error for age regression
                'gender_output': 'categorical_crossentropy',  # For gender classification
                'race_output': 'categorical_crossentropy'  # For race classification
            },
            loss_weights={
                'age_output': 1.0,
                'gender_output': 2.0,  # Higher weight as gender is easier to predict
                'race_output': 1.5
            },
            metrics={
                'age_output': ['mae', 'mse'],
                'gender_output': ['accuracy'],
                'race_output': ['accuracy']
            }
        )
        
        self.model = model
        print("Model built successfully!")
        return model
    
    def prepare_labels(self, y_gender, y_race):
        """
        Convert gender and race labels to categorical format
        
        Args:
            y_gender: Gender labels (0 or 1)
            y_race: Race labels (0-4)
            
        Returns:
            Tuple of (gender_categorical, race_categorical)
        """
        y_gender_cat = to_categorical(y_gender, num_classes=2)
        y_race_cat = to_categorical(y_race, num_classes=5)
        return y_gender_cat, y_race_cat
    
    def train(self, X_train, y_age_train, y_gender_train, y_race_train,
              X_val, y_age_val, y_gender_val, y_race_val,
              epochs=50, batch_size=32):
        """
        Train the model
        
        Args:
            X_train: Training images
            y_age_train: Training age labels
            y_gender_train: Training gender labels
            y_race_train: Training race labels
            X_val: Validation images
            y_age_val: Validation age labels
            y_gender_val: Validation gender labels
            y_race_val: Validation race labels
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Training history
        """
        print("\nPreparing training data...")
        
        # Convert categorical labels
        y_gender_train_cat, y_race_train_cat = self.prepare_labels(y_gender_train, y_race_train)
        y_gender_val_cat, y_race_val_cat = self.prepare_labels(y_gender_val, y_race_val)
        
        # Prepare training and validation data
        train_data = {
            'age_output': y_age_train,
            'gender_output': y_gender_train_cat,
            'race_output': y_race_train_cat
        }
        
        val_data = {
            'age_output': y_age_val,
            'gender_output': y_gender_val_cat,
            'race_output': y_race_val_cat
        }
        
        # Callbacks for better training
        callbacks = [
            # Save best model
            ModelCheckpoint(
                'backend/models/best_model.keras',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            # Stop if no improvement
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            # Reduce learning rate if stuck
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        print("\nStarting training...")
        print(f"Epochs: {epochs}, Batch size: {batch_size}")
        
        # Train the model
        history = self.model.fit(
            X_train,
            train_data,
            validation_data=(X_val, val_data),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history
        print("\n✅ Training complete!")
        return history
    
    def evaluate(self, X_test, y_age_test, y_gender_test, y_race_test):
        """
        Evaluate model on test set
        
        Args:
            X_test: Test images
            y_age_test: Test age labels
            y_gender_test: Test gender labels
            y_race_test: Test race labels
            
        Returns:
            Evaluation results
        """
        print("\nEvaluating model on test set...")
        
        # Prepare test labels
        y_gender_test_cat, y_race_test_cat = self.prepare_labels(y_gender_test, y_race_test)
        
        test_data = {
            'age_output': y_age_test,
            'gender_output': y_gender_test_cat,
            'race_output': y_race_test_cat
        }
        
        # Evaluate
        results = self.model.evaluate(X_test, test_data, verbose=1)
        
        # Print results
        print("\n" + "="*50)
        print("TEST RESULTS")
        print("="*50)
        print(f"Overall Loss: {results[0]:.4f}")
        print(f"\nAge Prediction:")
        print(f"  MAE: {results[1]:.2f} years")
        print(f"  MSE: {results[2]:.2f}")
        print(f"\nGender Classification:")
        print(f"  Accuracy: {results[4]*100:.2f}%")
        print(f"\nRace Classification:")
        print(f"  Accuracy: {results[6]*100:.2f}%")
        print("="*50 + "\n")
        
        return results
    
    def plot_training_history(self, save_path='backend/models/training_history.png'):
        """
        Plot training history
        
        Args:
            save_path: Path to save the plot
        """
        if self.history is None:
            print("No training history available!")
            return
        
        history = self.history.history
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Age MAE
        axes[0, 0].plot(history['age_output_mae'], label='Train')
        axes[0, 0].plot(history['val_age_output_mae'], label='Validation')
        axes[0, 0].set_title('Age Prediction MAE')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('MAE (years)')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Gender Accuracy
        axes[0, 1].plot(history['gender_output_accuracy'], label='Train')
        axes[0, 1].plot(history['val_gender_output_accuracy'], label='Validation')
        axes[0, 1].set_title('Gender Classification Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Race Accuracy
        axes[1, 0].plot(history['race_output_accuracy'], label='Train')
        axes[1, 0].plot(history['val_race_output_accuracy'], label='Validation')
        axes[1, 0].set_title('Race Classification Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Overall Loss
        axes[1, 1].plot(history['loss'], label='Train')
        axes[1, 1].plot(history['val_loss'], label='Validation')
        axes[1, 1].set_title('Overall Loss')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
        plt.close()
    
    def save_model(self, path='backend/models/face_attribute_model.keras'):
        """
        Save the trained model
        
        Args:
            path: Path to save the model
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"Model saved to {path}")


# Main execution
if __name__ == "__main__":
    print("="*50)
    print("FACE ATTRIBUTE MODEL TRAINING")
    print("="*50)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    with open('backend/models/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    print("Data loaded successfully!")
    print(f"Training samples: {len(data['X_train'])}")
    print(f"Validation samples: {len(data['X_val'])}")
    print(f"Test samples: {len(data['X_test'])}")
    
    # Initialize model
    model_builder = FaceAttributeModel(input_shape=(128, 128, 3))
    
    # Build model
    model = model_builder.build_multi_task_model(num_races=5)
    
    # Print model summary
    print("\n" + "="*50)
    print("MODEL ARCHITECTURE")
    print("="*50)
    model.summary()
    
    # Train model
    history = model_builder.train(
        X_train=data['X_train'],
        y_age_train=data['y_age_train'],
        y_gender_train=data['y_gender_train'],
        y_race_train=data['y_race_train'],
        X_val=data['X_val'],
        y_age_val=data['y_age_val'],
        y_gender_val=data['y_gender_val'],
        y_race_val=data['y_race_val'],
        epochs=30,  # Reduce to 30 for faster training, increase to 50-100 for better results
        batch_size=32
    )
    
    # Evaluate on test set
    model_builder.evaluate(
        X_test=data['X_test'],
        y_age_test=data['y_age_test'],
        y_gender_test=data['y_gender_test'],
        y_race_test=data['y_race_test']
    )
    
    # Plot training history
    model_builder.plot_training_history()
    
    # Save final model
    model_builder.save_model('backend/models/face_attribute_model.keras')
    
    print("\n✅ Training pipeline complete!")
    print("Model saved and ready for deployment.")