from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import base64
from PIL import Image
import io
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Load the trained model
MODEL_PATH = 'models/face_attribute_model.keras'
model = None

# Label mappings
RACE_LABELS = {
    0: 'White',
    1: 'Black',
    2: 'Asian',
    3: 'Indian',
    4: 'Others'
}

GENDER_LABELS = {
    0: 'Male',
    1: 'Female'
}

def load_model():
    """Load the trained model at startup"""
    global model
    try:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
            print("✅ Model loaded successfully!")
            print(f"Model input shape: {model.input_shape}")
            return True
        else:
            print(f"❌ Model not found at {MODEL_PATH}")
            print("Please train the model first using train_model.py")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def preprocess_image(image_data, target_size=(128, 128)):
    """
    Preprocess image for model prediction
    
    Args:
        image_data: Image as numpy array or PIL Image
        target_size: Target size for model input
        
    Returns:
        Preprocessed image array
    """
    try:
        # Convert to PIL Image if it's a numpy array
        if isinstance(image_data, np.ndarray):
            image = Image.fromarray(image_data)
        else:
            image = image_data
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize
        image = image.resize(target_size)
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Normalize to [0, 1]
        img_array = img_array.astype('float32') / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return None

def decode_base64_image(base64_string):
    """
    Decode base64 image string to PIL Image
    
    Args:
        base64_string: Base64 encoded image string
        
    Returns:
        PIL Image object
    """
    try:
        # Remove data URL prefix if present
        if 'base64,' in base64_string:
            base64_string = base64_string.split('base64,')[1]
        
        # Decode base64
        image_bytes = base64.b64decode(base64_string)
        
        # Convert to PIL Image
        image = Image.open(io.BytesIO(image_bytes))
        
        return image
    
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

def detect_face(image):
    """
    Detect face in image using OpenCV Haar Cascade
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        Cropped face image or None if no face detected
    """
    try:
        # Convert PIL Image to numpy array if needed
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Load face cascade classifier
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return None
        
        # Get the largest face
        largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
        x, y, w, h = largest_face
        
        # Add padding (20%)
        padding = int(0.2 * w)
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(img_array.shape[1] - x, w + 2 * padding)
        h = min(img_array.shape[0] - y, h + 2 * padding)
        
        # Crop face
        face_img = img_array[y:y+h, x:x+w]
        
        return Image.fromarray(face_img)
    
    except Exception as e:
        print(f"Error in face detection: {e}")
        return None

@app.route('/')
def index():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'model_loaded': model is not None,
        'message': 'Face Recognition API is running!'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Main prediction endpoint
    Expects JSON with base64 encoded image
    """
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train the model first.'
            }), 500
        
        # Get image from request
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({
                'success': False,
                'error': 'No image provided'
            }), 400
        
        # Decode base64 image
        image = decode_base64_image(data['image'])
        if image is None:
            return jsonify({
                'success': False,
                'error': 'Invalid image data'
            }), 400
        
        # Detect face
        face_image = detect_face(image)
        if face_image is None:
            return jsonify({
                'success': False,
                'error': 'No face detected in image'
            }), 400
        
        # Preprocess image
        processed_image = preprocess_image(face_image)
        if processed_image is None:
            return jsonify({
                'success': False,
                'error': 'Error preprocessing image'
            }), 500
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        
        # Parse predictions
        age_pred = float(predictions[0][0][0])
        gender_pred = predictions[1][0]
        race_pred = predictions[2][0]
        
        # Get predicted classes
        gender_class = int(np.argmax(gender_pred))
        race_class = int(np.argmax(race_pred))
        
        # Get confidence scores
        gender_confidence = float(gender_pred[gender_class])
        race_confidence = float(race_pred[race_class])
        
        # Prepare response
        result = {
            'success': True,
            'predictions': {
                'age': {
                    'value': round(age_pred, 1),
                    'range': f"{max(0, int(age_pred-5))}-{int(age_pred+5)}"
                },
                'gender': {
                    'value': GENDER_LABELS[gender_class],
                    'confidence': round(gender_confidence * 100, 2)
                },
                'race': {
                    'value': RACE_LABELS[race_class],
                    'confidence': round(race_confidence * 100, 2)
                }
            },
            'raw_predictions': {
                'age': round(age_pred, 2),
                'gender_probabilities': {
                    'Male': round(float(gender_pred[0]) * 100, 2),
                    'Female': round(float(gender_pred[1]) * 100, 2)
                },
                'race_probabilities': {
                    RACE_LABELS[i]: round(float(race_pred[i]) * 100, 2)
                    for i in range(len(race_pred))
                }
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        print(f"Error in prediction: {e}")
        return jsonify({
            'success': False,
            'error': f'Prediction error: {str(e)}'
        }), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 500
    
    return jsonify({
        'success': True,
        'info': {
            'input_shape': str(model.input_shape),
            'outputs': [
                'age (regression)',
                'gender (binary classification)',
                'race (multi-class classification)'
            ],
            'labels': {
                'gender': GENDER_LABELS,
                'race': RACE_LABELS
            }
        }
    })

if __name__ == '__main__':
    print("="*50)
    print("FACE RECOGNITION API SERVER")
    print("="*50)
    
    # Load model
    if load_model():
        print("\n🚀 Starting Flask server...")
        print("Server will run on: http://localhost:5000")
        print("\nEndpoints:")
        print("  GET  /          - Health check")
        print("  POST /predict   - Make predictions")
        print("  GET  /model-info - Get model information")
        print("\n" + "="*50 + "\n")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\n❌ Failed to start server: Model not loaded")
        print("Please run train_model.py first to train the model.")