"""
Flask Web Application for Breast Cancer Detection

This application provides a web interface for users to upload
histopathology images and get cancer detection predictions.
"""

import os
import sys
from pathlib import Path
from datetime import datetime

from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image

# Add src to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

from predict import BreastCancerPredictor

# Flask app configuration
app = Flask(__name__)
app.config['SECRET_KEY'] = 'breast-cancer-detection-2024'
app.config['UPLOAD_FOLDER'] = project_root / 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

# Ensure upload folder exists
app.config['UPLOAD_FOLDER'].mkdir(parents=True, exist_ok=True)

# Initialize predictor (lazy loading)
predictor = None


def get_predictor():
    """Lazy load the predictor to avoid loading model on import."""
    global predictor
    if predictor is None:
        model_path = project_root / 'models' / 'breast_cancer_model.pth'
        if model_path.exists():
            predictor = BreastCancerPredictor(str(model_path))
            print(f"Model loaded from {model_path}")
        else:
            print(f"Warning: Model not found at {model_path}")
            return None
    return predictor


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and return prediction."""
    # Check if file was uploaded
    if 'file' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No file uploaded'
        }), 400
    
    file = request.files['file']
    
    # Check if file was selected
    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'No file selected'
        }), 400
    
    # Check file extension
    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, BMP, TIFF'
        }), 400
    
    try:
        # Get predictor
        pred = get_predictor()
        if pred is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train the model first.'
            }), 500
        
        # Read and process image
        image = Image.open(file.stream)
        
        # Make prediction
        result = pred.predict_pil(image)
        
        # Format response
        response = {
            'success': True,
            'prediction': {
                'is_cancer': result['is_cancer'],
                'class_name': result['class_name'],
                'confidence': round(result['confidence'] * 100, 2),
                'probabilities': {
                    'healthy': round(result['probabilities']['non_idc'] * 100, 2),
                    'cancer': round(result['probabilities']['idc'] * 100, 2)
                }
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error processing image: {str(e)}'
        }), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    pred = get_predictor()
    return jsonify({
        'status': 'healthy',
        'model_loaded': pred is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    return jsonify({
        'success': False,
        'error': 'File is too large. Maximum size is 16MB.'
    }), 413


@app.errorhandler(404)
def not_found(e):
    """Handle 404 error."""
    return redirect(url_for('index'))


if __name__ == '__main__':
    print("\n" + "="*60)
    print("Breast Cancer Detection Web Application")
    print("="*60)
    
    # Check if model exists
    model_path = project_root / 'models' / 'breast_cancer_model.pth'
    if model_path.exists():
        print(f"[OK] Model found at: {model_path}")
        # Pre-load the model
        get_predictor()
    else:
        print(f"[WARNING] Model not found at: {model_path}")
        print("  Run train.py to train the model first.")
    
    print("\n" + "-"*60)
    print("Starting Flask server...")
    print("Open http://localhost:5000 in your browser")
    print("-"*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
