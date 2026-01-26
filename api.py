#!/usr/bin/env python3
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
from datetime import datetime
import shap
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import base64
from io import BytesIO

app = Flask(__name__)

# Load models
dir_path = os.path.dirname(os.path.realpath(__file__))
model_path = os.path.join(dir_path, 'model')

try:
    classifier = joblib.load(os.path.join(model_path, 't-nose_classification_model.sav'))
    regressor = joblib.load(os.path.join(model_path, 't-nose_regression_model.sav'))
    scaler = joblib.load(os.path.join(model_path, 'scaler_enose.sav'))
    print("Models loaded successfully!")
    
    # Initialize SHAP explainer for both models
    # Feature names for 10 sensors
    feature_names = [f'Sensor {i+1}' for i in range(10)]
    explainer_class = shap.Explainer(classifier)
    explainer_reg = shap.Explainer(regressor)
    print("SHAP explainers initialized!")
except Exception as e:
    print(f"Error loading models: {str(e)}")
    classifier = None
    regressor = None
    scaler = None
    explainer_class = None
    explainer_reg = None

# Feature names global variable
feature_names = [f'Sensor {i+1}' for i in range(10)]

def get_label(x):
    """Convert numeric class to label"""
    if x == 0:
        return 'A'
    elif x == 1:
        return 'C'
    elif x == 2:
        return 'D'
    elif x == 3:
        return 'E'
    elif x == 4:
        return 'F'
    else:
        return 'Unknown'

def sinkronisasi_tvc(kelas, tvc):
    """Synchronize TVC value with class prediction"""
    # Kelas A: < 3
    if kelas == 'A':
        if tvc >= 3:
            tvc = 2.99
    # Kelas C: 3-4
    elif kelas == 'C':
        if tvc < 3:
            tvc = 3.0
        elif tvc >= 4:
            tvc = 3.99
    # Kelas D: 4-5
    elif kelas == 'D':
        if tvc < 4:
            tvc = 4.0
        elif tvc >= 5:
            tvc = 4.99
    # Kelas E: 5-6
    elif kelas == 'E':
        if tvc < 5:
            tvc = 5.0
        elif tvc >= 6:
            tvc = 5.99
    # Kelas F: >= 6
    elif kelas == 'F':
        if tvc < 6:
            tvc = 6.0
    return tvc

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint untuk prediksi kualitas sampel
    
    Request JSON format:
    {
        "data": [[sensor1, sensor2, ..., sensor10]]
    }
    
    Response JSON format:
    {
        "classification": "A/C/D/E/F",
        "regression_value": float,
        "synchronized_value": float,
        "timestamp": "YYYY-MM-DD HH:MM:SS"
    }
    """
    try:
        if not classifier or not regressor or not scaler:
            return jsonify({
                'error': 'Models not loaded properly',
                'status': 'error'
            }), 500
        
        # Get data from request
        data = request.get_json()
        
        if 'data' not in data:
            return jsonify({
                'error': 'Missing "data" field in request',
                'status': 'error'
            }), 400
        
        # Convert to DataFrame
        input_data = np.array(data['data'])
        
        # Validate input shape (should be 10 sensors)
        if input_data.shape[1] != 10:
            return jsonify({
                'error': f'Expected 10 sensor values, got {input_data.shape[1]}',
                'status': 'error'
            }), 400
        
        # Scale the data
        scaled_data = scaler.transform(input_data)
        
        # Classification prediction
        class_pred = classifier.predict(scaled_data)[0]
        print(f"Raw classification prediction: {class_pred}, type: {type(class_pred)}")
        
        # Check if prediction is already a string label or numeric
        if isinstance(class_pred, (str, np.str_)):
            class_label = str(class_pred)
        else:
            class_label = get_label(class_pred)
        
        print(f"Final classification label: {class_label}")
        
        # Regression prediction (TVC value)
        tvc_pred = regressor.predict(scaled_data)[0]
        
        # Synchronize TVC with classification
        tvc_sync = sinkronisasi_tvc(class_label, tvc_pred)
        
        # Prepare response
        response = {
            'classification': class_label,
            'regression_value': float(tvc_pred),
            'synchronized_value': float(tvc_sync),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'status': 'success'
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    models_status = {
        'classifier': classifier is not None,
        'regressor': regressor is not None,
        'scaler': scaler is not None
    }
    
    return jsonify({
        'status': 'running',
        'models': models_status,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }), 200

@app.route('/test', methods=['POST'])
def test():
    """
    Test endpoint with sample data
    
    Request JSON format:
    {
        "sensors": [sensor1, sensor2, ..., sensor10]
    }
    """
    try:
        data = request.get_json()
        
        if 'sensors' in data:
            sensor_data = [data['sensors']]
        else:
            # Use default test data if not provided
            sensor_data = [[244, 231, 118, 218, 424, 75, 398, 182, 43, 32]]
        
        # Make prediction
        result = predict_internal(sensor_data)
        
        return jsonify({
            'input': sensor_data[0],
            'result': result,
            'status': 'success'
        }), 200
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

def predict_internal(data):
    """Internal prediction function"""
    if not classifier or not regressor or not scaler:
        raise Exception("Models not loaded")
    
    input_data = np.array(data)
    scaled_data = scaler.transform(input_data)
    
    class_pred = classifier.predict(scaled_data)[0]
    
    # Check if prediction is already a string label or numeric
    if isinstance(class_pred, (str, np.str_)):
        class_label = str(class_pred)
    else:
        class_label = get_label(class_pred)
    
    tvc_pred = regressor.predict(scaled_data)[0]
    tvc_sync = sinkronisasi_tvc(class_label, tvc_pred)
    
    return {
        'classification': class_label,
        'regression_value': float(tvc_pred),
        'synchronized_value': float(tvc_sync)
    }

@app.route('/predict_with_xai', methods=['POST'])
def predict_with_xai():
    """
    Endpoint untuk prediksi dengan XAI (Explainable AI) untuk web monitoring
    
    Request JSON format:
    {
        "data": [[sensor1, sensor2, ..., sensor10]]
    }
    
    Response JSON format:
    {
        "input_features": [sensor1, sensor2, ...],
        "classification": "A/C/D/E/F",
        "regression_value": float,
        "synchronized_value": float,
        "xai_classification_html": "<html>...</html>",
        "xai_regression_html": "<html>...</html>",
        "timestamp": "YYYY-MM-DD HH:MM:SS",
        "status": "success"
    }
    """
    try:
        if not classifier or not regressor or not scaler or not explainer_class or not explainer_reg:
            return jsonify({
                'error': 'Models or explainers not loaded properly',
                'status': 'error'
            }), 500
        
        # Get data from request
        data = request.get_json()
        
        if 'data' not in data:
            return jsonify({
                'error': 'Missing "data" field in request',
                'status': 'error'
            }), 400
        
        # Convert to numpy array
        input_data = np.array(data['data'])
        
        # Validate input shape (should be 10 sensors)
        if input_data.shape[1] != 10:
            return jsonify({
                'error': f'Expected 10 sensor values, got {input_data.shape[1]}',
                'status': 'error'
            }), 400
        
        # Scale the data
        scaled_data = scaler.transform(input_data)
        
        # Classification prediction
        class_pred = classifier.predict(scaled_data)[0]
        
        # Get prediction probabilities
        class_proba = classifier.predict_proba(scaled_data)[0]
        
        # Check if prediction is already a string label or numeric
        if isinstance(class_pred, (str, np.str_)):
            class_label = str(class_pred)
        else:
            class_label = get_label(class_pred)
        
        # Regression prediction (TVC value)
        tvc_pred = regressor.predict(scaled_data)[0]
        
        # Synchronize TVC with classification
        tvc_sync = sinkronisasi_tvc(class_label, tvc_pred)
        
        # Generate SHAP values for classification
        shap_values_class = explainer_class.shap_values(scaled_data)
        
        # Generate SHAP values for regression
        shap_values_reg = explainer_reg.shap_values(scaled_data)
        
        # Generate XAI HTML visualizations
        xai_classification_html = generate_xai_classification_html(shap_values_class, scaled_data, input_data[0], class_label, class_proba)
        xai_regression_html = generate_xai_regression_html(shap_values_reg, scaled_data, input_data[0], tvc_sync)
        
        # Prepare response
        response = {
            'input_features': input_data[0].tolist(),
            'classification': class_label,
            'regression_value': float(tvc_pred),
            'synchronized_value': float(tvc_sync),
            'xai_classification_html': xai_classification_html,
            'xai_regression_html': xai_regression_html,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'status': 'success'
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

def generate_xai_classification_html(shap_values_class, scaled_data, original_data, predicted_class, class_probabilities):
    """
    Generate HTML visualization for Classification XAI
    
    Args:
        shap_values_class: SHAP values from classifier.shap_values()
        scaled_data: Scaled sensor data
        original_data: Original sensor values
        predicted_class: Predicted class label (A/C/D/E/F)
        class_probabilities: Array of probabilities for each class [A, C, D, E, F]
    
    Returns:
        str: HTML string containing the visualization
    """
    try:
        # For multi-class, get the SHAP values for the predicted class
        # Map class to index
        class_map = {'A': 0, 'C': 1, 'D': 2, 'E': 3, 'F': 4}
        class_idx = class_map.get(predicted_class, 0)
        
        # Find class with highest probability
        class_labels = ['A', 'C', 'D', 'E', 'F']
        max_prob_idx = np.argmax(class_probabilities)
        max_prob_class = class_labels[max_prob_idx]
        max_prob_value = class_probabilities[max_prob_idx]
        
        # Handle multi-class output: shap_values shape is (batch, features, classes)
        # Select SHAP values for the predicted class (1D array of features)
        if len(shap_values_class.shape) == 3:
            # Shape: (1, 10, 5) -> select (0, :, class_idx) -> (10,)
            shap_vals = shap_values_class[0, :, class_idx]
            base_val = explainer_class.expected_value[class_idx]
        elif len(shap_values_class.shape) == 2:
            # Shape: (10, 5) -> select (:, class_idx) -> (10,)
            shap_vals = shap_values_class[:, class_idx]
            base_val = explainer_class.expected_value[class_idx]
        else:
            # Fallback for binary or single output
            shap_vals = shap_values_class[0] if len(shap_values_class.shape) > 1 else shap_values_class
            base_val = explainer_class.expected_value
        
        # Create SHAP Explanation object
        shap_explanation = shap.Explanation(
            values=shap_vals,
            base_values=base_val,
            data=scaled_data[0],
            feature_names=feature_names
        )
        
        # Create figure for waterfall plot
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(shap_explanation, max_display=10, show=False)
        
        # Save plot to bytes buffer
        buf = BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        
        # Encode to base64
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        
        # Create HTML with image and probability info
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>XAI Classification</title>
            <style>
                body {{
                    margin: 0;
                    padding: 20px;
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    align-items: center;
                    min-height: 100vh;
                    background-color: #ffffff;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                }}
                .info-box {{
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 20px 40px;
                    border-radius: 10px;
                    margin-bottom: 20px;
                    text-align: center;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                }}
                .class-label {{
                    font-size: 48px;
                    font-weight: bold;
                    margin: 0;
                }}
                .probability {{
                    font-size: 24px;
                    margin: 10px 0 0 0;
                    opacity: 0.95;
                }}
                img {{
                    max-width: 100%;
                    height: auto;
                    border-radius: 8px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                }}
            </style>
        </head>
        <body>
            <div class="info-box">
                <p class="class-label">Kelas {max_prob_class}</p>
                <p class="probability">Probabilitas: {max_prob_value*100:.2f}%</p>
            </div>
            <img src="data:image/png;base64,{img_base64}" alt="XAI Classification Explanation">
        </body>
        </html>
        """
        
        return html_content
        
    except Exception as e:
        error_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>XAI Error</title>
            <style>
                body {{ font-family: Arial, sans-serif; padding: 20px; }}
                .error {{ color: red; background-color: #fee; padding: 15px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <div class="error">
                <h2>Error generating Classification XAI</h2>
                <p>{str(e)}</p>
            </div>
        </body>
        </html>
        """
        return error_html

def generate_xai_regression_html(shap_values_reg, scaled_data, original_data, prediction):
    """
    Generate HTML visualization for Regression XAI
    
    Args:
        shap_values_reg: SHAP values from regressor.shap_values()
        scaled_data: Scaled sensor data
        original_data: Original sensor values
        prediction: Final synchronized TVC prediction
    
    Returns:
        str: HTML string containing the visualization
    """
    try:
        # Create SHAP Explanation object
        shap_explanation = shap.Explanation(
            values=shap_values_reg[0],
            base_values=explainer_reg.expected_value,
            data=scaled_data[0],
            feature_names=feature_names
        )
        
        # Create figure for waterfall plot
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(shap_explanation, max_display=10, show=False)
        
        # Save plot to bytes buffer
        buf = BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        
        # Encode to base64
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        
        # Create simple HTML with only the image
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>XAI Regression</title>
            <style>
                body {{
                    margin: 0;
                    padding: 0;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    min-height: 100vh;
                    background-color: #ffffff;
                }}
                img {{
                    max-width: 100%;
                    height: auto;
                }}
            </style>
        </head>
        <body>
            <img src="data:image/png;base64,{img_base64}" alt="XAI Regression Explanation">
        </body>
        </html>
        """
        
        return html_content
        
    except Exception as e:
        error_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>XAI Error</title>
            <style>
                body {{ font-family: Arial, sans-serif; padding: 20px; }}
                .error {{ color: red; background-color: #fee; padding: 15px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <div class="error">
                <h2>Error generating Regression XAI</h2>
                <p>{str(e)}</p>
            </div>
        </body>
        </html>
        """
        return error_html

if __name__ == '__main__':
    print("=" * 50)
    print("T-NOSE Prediction API Server")
    print("=" * 50)
    print(f"Models directory: {model_path}")
    print(f"Classifier loaded: {classifier is not None}")
    print(f"Regressor loaded: {regressor is not None}")
    print(f"Scaler loaded: {scaler is not None}")
    print(f"SHAP Explainer (Classification): {explainer_class is not None}")
    print(f"SHAP Explainer (Regression): {explainer_reg is not None}")
    print("="*50)
    print("\nEndpoints:")
    print("  POST /predict - Main prediction endpoint (untuk alat)")
    print("  POST /predict_with_xai - Prediction with XAI (untuk web monitoring)")
    print("  GET  /health  - Health check")
    # print("  POST /test    - Test with sample data")
    print("=" * 50)
    print("\nStarting server on http://127.0.0.1:5000")
    print("Press CTRL+C to stop\n")
    
    app.run(host='127.0.0.1', port=5000, debug=False)
