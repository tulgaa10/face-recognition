import os
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
import pickle

class UTKFacePreprocessor:
    """
    Preprocessor for UTKFace dataset
    Handles loading, parsing, and preparing data for training
    """
    
    def __init__(self, dataset_path, img_size=(128, 128)):
        """
        Initialize preprocessor
        
        Args:
            dataset_path: Path to UTKFace images folder
            img_size: Target image size (width, height)
        """
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.race_labels = {
            0: 'White',
            1: 'Black',
            2: 'Asian',
            3: 'Indian',
            4: 'Others'
        }
        self.gender_labels = {
            0: 'Male',
            1: 'Female'
        }
        
    def parse_filename(self, filename):
        """
        Parse UTKFace filename to extract labels
        Format: [age]_[gender]_[race]_[date&time].jpg
        
        Args:
            filename: Image filename
            
        Returns:
            Dictionary with age, gender, race or None if invalid
        """
        try:
            parts = filename.split('_')
            if len(parts) < 3:
                return None
            
            age = int(parts[0])
            gender = int(parts[1])
            race = int(parts[2])
            
            # Validate values
            if age < 0 or age > 116:
                return None
            if gender not in [0, 1]:
                return None
            if race not in [0, 1, 2, 3, 4]:
                return None
            
            return {
                'age': age,
                'gender': gender,
                'race': race
            }
        except (ValueError, IndexError):
            return None
    
    def load_and_preprocess_image(self, img_path):
        """
        Load and preprocess a single image
        
        Args:
            img_path: Path to image file
            
        Returns:
            Preprocessed image array or None if failed
        """
        try:
            # Read image
            img = cv2.imread(img_path)
            if img is None:
                return None
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize image
            img = cv2.resize(img, self.img_size)
            
            # Normalize pixel values to [0, 1]
            img = img.astype('float32') / 255.0
            
            return img
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return None
    
    def load_dataset(self, max_samples=None):
        """
        Load entire UTKFace dataset
        
        Args:
            max_samples: Maximum number of samples to load (None for all)
            
        Returns:
            Tuple of (images, ages, genders, races)
        """
        print("Loading UTKFace dataset...")
        
        images = []
        ages = []
        genders = []
        races = []
        
        # Get all image files
        image_files = [f for f in os.listdir(self.dataset_path) 
                      if f.endswith('.jpg') or f.endswith('.png')]
        
        if max_samples:
            image_files = image_files[:max_samples]
        
        total_files = len(image_files)
        failed_count = 0
        
        for idx, filename in enumerate(image_files):
            if (idx + 1) % 1000 == 0:
                print(f"Processed {idx + 1}/{total_files} images...")
            
            # Parse labels from filename
            labels = self.parse_filename(filename)
            if labels is None:
                failed_count += 1
                continue
            
            # Load and preprocess image
            img_path = os.path.join(self.dataset_path, filename)
            img = self.load_and_preprocess_image(img_path)
            
            if img is None:
                failed_count += 1
                continue
            
            # Append to lists
            images.append(img)
            ages.append(labels['age'])
            genders.append(labels['gender'])
            races.append(labels['race'])
        
        print(f"\nDataset loading complete!")
        print(f"Successfully loaded: {len(images)} images")
        print(f"Failed to load: {failed_count} images")
        
        # Convert to numpy arrays
        images = np.array(images)
        ages = np.array(ages)
        genders = np.array(genders)
        races = np.array(races)
        
        return images, ages, genders, races
    
    def prepare_data_splits(self, images, ages, genders, races, 
                           test_size=0.2, val_size=0.1):
        """
        Split data into train, validation, and test sets
        
        Args:
            images: Array of preprocessed images
            ages: Array of age labels
            genders: Array of gender labels
            races: Array of race labels
            test_size: Proportion for test set
            val_size: Proportion for validation set (from training set)
            
        Returns:
            Dictionary with train, val, test splits
        """
        print("\nSplitting dataset...")
        
        # First split: train+val and test
        X_temp, X_test, y_age_temp, y_age_test, y_gender_temp, y_gender_test, \
        y_race_temp, y_race_test = train_test_split(
            images, ages, genders, races,
            test_size=test_size,
            random_state=42,
            stratify=genders  # Stratify by gender for balanced splits
        )
        
        # Second split: train and val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_age_train, y_age_val, y_gender_train, y_gender_val, \
        y_race_train, y_race_val = train_test_split(
            X_temp, y_age_temp, y_gender_temp, y_race_temp,
            test_size=val_size_adjusted,
            random_state=42,
            stratify=y_gender_temp
        )
        
        print(f"Training set: {len(X_train)} images")
        print(f"Validation set: {len(X_val)} images")
        print(f"Test set: {len(X_test)} images")
        
        return {
            'X_train': X_train, 'y_age_train': y_age_train,
            'y_gender_train': y_gender_train, 'y_race_train': y_race_train,
            'X_val': X_val, 'y_age_val': y_age_val,
            'y_gender_val': y_gender_val, 'y_race_val': y_race_val,
            'X_test': X_test, 'y_age_test': y_age_test,
            'y_gender_test': y_gender_test, 'y_race_test': y_race_test
        }
    
    def save_preprocessed_data(self, data_splits, output_path='backend/models'):
        """
        Save preprocessed data to disk
        
        Args:
            data_splits: Dictionary with train/val/test splits
            output_path: Directory to save the data
        """
        os.makedirs(output_path, exist_ok=True)
        
        output_file = os.path.join(output_path, 'preprocessed_data.pkl')
        
        print(f"\nSaving preprocessed data to {output_file}...")
        with open(output_file, 'wb') as f:
            pickle.dump(data_splits, f)
        
        print("Data saved successfully!")
    
    def get_dataset_statistics(self, ages, genders, races):
        """
        Print dataset statistics
        
        Args:
            ages: Array of age labels
            genders: Array of gender labels
            races: Array of race labels
        """
        print("\n" + "="*50)
        print("DATASET STATISTICS")
        print("="*50)
        
        print(f"\nTotal samples: {len(ages)}")
        
        print("\nAge distribution:")
        print(f"  Min age: {np.min(ages)}")
        print(f"  Max age: {np.max(ages)}")
        print(f"  Mean age: {np.mean(ages):.2f}")
        print(f"  Median age: {np.median(ages):.2f}")
        
        print("\nGender distribution:")
        unique, counts = np.unique(genders, return_counts=True)
        for gender_id, count in zip(unique, counts):
            print(f"  {self.gender_labels[gender_id]}: {count} ({count/len(genders)*100:.1f}%)")
        
        print("\nRace distribution:")
        unique, counts = np.unique(races, return_counts=True)
        for race_id, count in zip(unique, counts):
            print(f"  {self.race_labels[race_id]}: {count} ({count/len(races)*100:.1f}%)")
        
        print("="*50 + "\n")


# Main execution
if __name__ == "__main__":
    # Initialize preprocessor
    # IMPORTANT: Update this path to your UTKFace dataset location
    DATASET_PATH = r"C:\\Users\\tulga\\Desktop\\face-recognition-app\\dataset\\UTKFace\\utkface_aligned_cropped\\UTKFace"
    
    preprocessor = UTKFacePreprocessor(
        dataset_path=DATASET_PATH,
        img_size=(128, 128)  # Model input size
    )
    
    # Load dataset (use max_samples=1000 for quick testing)
    # Remove max_samples parameter to load full dataset
    images, ages, genders, races = preprocessor.load_dataset(max_samples=5000)
    
    # Show dataset statistics
    preprocessor.get_dataset_statistics(ages, genders, races)
    
    # Split data into train/val/test
    data_splits = preprocessor.prepare_data_splits(
        images, ages, genders, races,
        test_size=0.2,
        val_size=0.1
    )
    
    # Save preprocessed data
    preprocessor.save_preprocessed_data(data_splits)
    
    print("\n✅ Data preprocessing complete!")
    print("You can now proceed to model training.")