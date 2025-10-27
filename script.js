// Configuration
const API_URL = 'http://localhost:5000';

// DOM Elements
const uploadBtn = document.getElementById('uploadBtn');
const webcamBtn = document.getElementById('webcamBtn');
const fileInput = document.getElementById('fileInput');
const imagePreview = document.getElementById('imagePreview');
const webcam = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const webcamControls = document.getElementById('webcamControls');
const captureBtn = document.getElementById('captureBtn');
const stopWebcamBtn = document.getElementById('stopWebcamBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultsBox = document.getElementById('resultsBox');
const loadingSpinner = document.getElementById('loadingSpinner');
const errorMessage = document.getElementById('errorMessage');

// State
let currentImageData = null;
let webcamStream = null;

// Event Listeners
uploadBtn.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', handleFileSelect);
webcamBtn.addEventListener('click', startWebcam);
captureBtn.addEventListener('click', capturePhoto);
stopWebcamBtn.addEventListener('click', stopWebcam);
analyzeBtn.addEventListener('click', analyzeFace);

/**
 * Handle file selection from upload
 */
function handleFileSelect(event) {
    const file = event.target.files[0];
    if (!file) return;

    // Check if file is an image
    if (!file.type.startsWith('image/')) {
        showError('Please select a valid image file');
        return;
    }

    // Read and display image
    const reader = new FileReader();
    reader.onload = (e) => {
        displayImage(e.target.result);
        currentImageData = e.target.result;
    };
    reader.readAsDataURL(file);
}

/**
 * Display image in preview box
 */
function displayImage(imageSrc) {
    stopWebcam(); // Stop webcam if running
    
    imagePreview.innerHTML = `<img src="${imageSrc}" alt="Preview">`;
    analyzeBtn.style.display = 'block';
    hideError();
}

/**
 * Start webcam stream
 */
async function startWebcam() {
    try {
        // Request camera permission
        webcamStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user' }
        });

        // Display webcam feed
        webcam.srcObject = webcamStream;
        webcam.style.display = 'block';
        imagePreview.style.display = 'none';
        webcamControls.style.display = 'flex';
        analyzeBtn.style.display = 'none';
        
        hideError();
    } catch (error) {
        console.error('Error accessing webcam:', error);
        showError('Could not access webcam. Please check permissions.');
    }
}

/**
 * Capture photo from webcam
 */
function capturePhoto() {
    // Set canvas size to match video
    canvas.width = webcam.videoWidth;
    canvas.height = webcam.videoHeight;

    // Draw video frame to canvas
    const ctx = canvas.getContext('2d');
    ctx.drawImage(webcam, 0, 0);

    // Convert canvas to base64 image
    currentImageData = canvas.toDataURL('image/jpeg');

    // Display captured image
    displayImage(currentImageData);
    stopWebcam();
}

/**
 * Stop webcam stream
 */
function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
    }
    webcam.style.display = 'none';
    webcamControls.style.display = 'none';
    imagePreview.style.display = 'flex';
}

/**
 * Analyze face using backend API
 */
async function analyzeFace() {
    if (!currentImageData) {
        showError('Please select or capture an image first');
        return;
    }

    // Show loading
    loadingSpinner.style.display = 'block';
    resultsBox.innerHTML = '<p class="placeholder-text">Analyzing...</p>';
    hideError();

    try {
        // Send request to backend
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                image: currentImageData
            })
        });

        const data = await response.json();

        // Hide loading
        loadingSpinner.style.display = 'none';

        if (data.success) {
            displayResults(data.predictions, data.raw_predictions);
        } else {
            showError(data.error || 'Failed to analyze face');
            resultsBox.innerHTML = '<p class="placeholder-text">Analysis failed</p>';
        }
    } catch (error) {
        console.error('Error analyzing face:', error);
        loadingSpinner.style.display = 'none';
        showError('Could not connect to server. Make sure Flask server is running.');
        resultsBox.innerHTML = '<p class="placeholder-text">Connection error</p>';
    }
}

/**
 * Display analysis results
 */
function displayResults(predictions, rawPredictions) {
    const { age, gender, race } = predictions;

    // Create results HTML
    const resultsHTML = `
        <div class="result-item">
            <div class="result-label">👤 Age</div>
            <div class="result-value">${age.value} years</div>
            <div class="result-confidence">Range: ${age.range} years</div>
        </div>

        <div class="result-item">
            <div class="result-label">⚧ Gender</div>
            <div class="result-value">${gender.value}</div>
            <div class="result-confidence">Confidence: ${gender.confidence}%</div>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: ${gender.confidence}%"></div>
            </div>
        </div>

        <div class="result-item">
            <div class="result-label">🌍 Race/Ethnicity</div>
            <div class="result-value">${race.value}</div>
            <div class="result-confidence">Confidence: ${race.confidence}%</div>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: ${race.confidence}%"></div>
            </div>
        </div>

        <div class="detailed-results">
            <h4>📊 Detailed Probabilities</h4>
            
            <div style="margin-bottom: 15px;">
                <strong>Gender Distribution:</strong>
                ${Object.entries(rawPredictions.gender_probabilities)
                    .map(([label, prob]) => `
                        <div class="probability-item">
                            <span class="probability-label">${label}</span>
                            <span class="probability-value">${prob}%</span>
                        </div>
                    `).join('')}
            </div>

            <div>
                <strong>Race/Ethnicity Distribution:</strong>
                ${Object.entries(rawPredictions.race_probabilities)
                    .sort((a, b) => b[1] - a[1])
                    .map(([label, prob]) => `
                        <div class="probability-item">
                            <span class="probability-label">${label}</span>
                            <span class="probability-value">${prob}%</span>
                        </div>
                    `).join('')}
            </div>
        </div>
    `;

    resultsBox.innerHTML = resultsHTML;

    // Animate confidence bars
    setTimeout(() => {
        document.querySelectorAll('.confidence-fill').forEach(bar => {
            const width = bar.style.width;
            bar.style.width = '0%';
            setTimeout(() => {
                bar.style.width = width;
            }, 100);
        });
    }, 100);
}

/**
 * Show error message
 */
function showError(message) {
    errorMessage.textContent = `⚠️ ${message}`;
    errorMessage.style.display = 'block';
    
    // Auto-hide after 5 seconds
    setTimeout(() => {
        hideError();
    }, 5000);
}

/**
 * Hide error message
 */
function hideError() {
    errorMessage.style.display = 'none';
}

/**
 * Check if backend server is running
 */
async function checkServerStatus() {
    try {
        const response = await fetch(`${API_URL}/`);
        const data = await response.json();
        
        if (data.model_loaded) {
            console.log('✅ Server is running and model is loaded');
        } else {
            showError('Server is running but model is not loaded. Please train the model first.');
        }
    } catch (error) {
        console.warn('⚠️ Could not connect to server. Make sure Flask server is running on http://localhost:5000');
    }
}

// Initialize: Check server status on page load
document.addEventListener('DOMContentLoaded', () => {
    checkServerStatus();
    console.log('Face Recognition System initialized');
});