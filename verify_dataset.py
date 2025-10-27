"""
Quick script to verify UTKFace dataset setup
"""
import os
from collections import Counter

# CHANGE THIS to your actual dataset path
DATASET_PATH = r"C:\\Users\\tulga\\Desktop\\face-recognition-app\\dataset\\UTKFace\\utkface_aligned_cropped\\UTKFace"

print("="*60)
print("UTKFace Dataset Verification")
print("="*60)

# Check if directory exists
if not os.path.exists(DATASET_PATH):
    print(f"\n❌ ERROR: Directory not found: {DATASET_PATH}")
    print("\nPlease update DATASET_PATH in this script to point to:")
    print("  - utkface_aligned_cropped folder (recommended)")
    print("  - or crop_part1 folder")
    print("\nExample paths:")
    print("  Windows: DATASET_PATH = 'C:/Users/YourName/Downloads/utkface_aligned_cropped'")
    print("  Mac: DATASET_PATH = '/Users/username/Downloads/utkface_aligned_cropped'")
    print("  Linux: DATASET_PATH = '/home/username/Downloads/utkface_aligned_cropped'")
    exit(1)

print(f"\n✅ Directory found: {DATASET_PATH}")

# Get all image files
image_files = [f for f in os.listdir(DATASET_PATH) 
               if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

total_images = len(image_files)
print(f"\n📊 Total images found: {total_images}")

if total_images == 0:
    print("\n❌ ERROR: No images found in directory!")
    print("Make sure the folder contains .jpg files")
    exit(1)

if total_images < 1000:
    print(f"\n⚠️  WARNING: Only {total_images} images found.")
    print("Expected 20,000+ images. You may have the wrong folder.")

# Parse a few sample filenames
print("\n📝 Sample filenames (first 5):")
for i, filename in enumerate(image_files[:5]):
    print(f"  {i+1}. {filename}")

# Validate filename format
print("\n🔍 Validating filename format...")
valid_count = 0
invalid_files = []

for filename in image_files[:100]:  # Check first 100 files
    try:
        parts = filename.split('_')
        if len(parts) >= 3:
            age = int(parts[0])
            gender = int(parts[1])
            race = int(parts[2])
            
            # Validate ranges
            if 0 <= age <= 116 and gender in [0, 1] and race in [0, 1, 2, 3, 4]:
                valid_count += 1
            else:
                invalid_files.append(filename)
        else:
            invalid_files.append(filename)
    except (ValueError, IndexError):
        invalid_files.append(filename)

print(f"  ✅ Valid format: {valid_count}/100 files checked")

if invalid_files:
    print(f"  ⚠️  Invalid format: {len(invalid_files)} files")
    print("  First few invalid files:")
    for f in invalid_files[:3]:
        print(f"    - {f}")

# Parse all labels for statistics
print("\n📈 Parsing dataset labels...")
ages = []
genders = []
races = []

for filename in image_files:
    try:
        parts = filename.split('_')
        if len(parts) >= 3:
            age = int(parts[0])
            gender = int(parts[1])
            race = int(parts[2])
            
            if 0 <= age <= 116 and gender in [0, 1] and race in [0, 1, 2, 3, 4]:
                ages.append(age)
                genders.append(gender)
                races.append(race)
    except:
        continue

print(f"\n📊 Successfully parsed: {len(ages)} images")

# Statistics
if ages:
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    print(f"\n🎂 Age Statistics:")
    print(f"  Min age: {min(ages)}")
    print(f"  Max age: {max(ages)}")
    print(f"  Average age: {sum(ages)/len(ages):.1f}")
    
    print(f"\n⚧ Gender Distribution:")
    gender_counter = Counter(genders)
    gender_labels = {0: 'Male', 1: 'Female'}
    for gender_id, count in gender_counter.items():
        percentage = (count / len(genders)) * 100
        print(f"  {gender_labels[gender_id]}: {count} ({percentage:.1f}%)")
    
    print(f"\n🌍 Race Distribution:")
    race_counter = Counter(races)
    race_labels = {0: 'White', 1: 'Black', 2: 'Asian', 3: 'Indian', 4: 'Others'}
    for race_id, count in sorted(race_counter.items()):
        percentage = (count / len(races)) * 100
        print(f"  {race_labels[race_id]}: {count} ({percentage:.1f}%)")

# Final verdict
print("\n" + "="*60)
print("VERIFICATION RESULT")
print("="*60)

if total_images >= 10000 and valid_count >= 95:
    print("\n✅ Dataset is ready to use!")
    print("\nNext steps:")
    print("  1. Update DATASET_PATH in data_preprocessing.py to:")
    print(f"     DATASET_PATH = '{DATASET_PATH}'")
    print("  2. Run: python data_preprocessing.py")
elif total_images >= 1000:
    print("\n⚠️  Dataset seems OK but smaller than expected")
    print(f"Found {total_images} images (expected 20,000+)")
    print("\nYou can still proceed, but accuracy might be lower.")
    print("Make sure you're using the 'utkface_aligned_cropped' folder.")
else:
    print("\n❌ Dataset verification failed")
    print(f"Only found {total_images} images")
    print("\nPlease check:")
    print("  1. You're pointing to the correct folder")
    print("  2. The folder contains .jpg files")
    print("  3. You extracted the entire dataset")

print("="*60)