import matplotlib
matplotlib.use('Agg')  # Set the backend to Agg before importing pyplot
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import seaborn as sns
import requests
import google.generativeai as genai
from gemini_weather import get_weather_data

def predict_soil_moisture(data):
    """Predict soil moisture using linear regression and create visualization"""
    try:
        # Prepare input features
        input_features = np.array([
            data['temperature'],
            data['humidity'],
            data['rainfall'],
            data['wind_speed'],
            data['organic_matter']
        ]).reshape(1, -1)
        
        # Log input features
        logger.info(f"Input features: {input_features}")
        
        # Scale the input features
        scaled_features = soil_moisture_scaler.transform(input_features)
        logger.info(f"Scaled features: {scaled_features}")
        
        # Make prediction
        predicted_moisture = soil_moisture_model.predict(scaled_features)[0]
        logger.info(f"Raw predicted moisture: {predicted_moisture}")
        
        # Only clip to maximum of 100%
        predicted_moisture = min(100, predicted_moisture)
        
        # Create regression line visualization
        plt.figure(figsize=(12, 8))
        
        # Create a more detailed visualization
        features = ['Temperature', 'Humidity', 'Rainfall', 'Wind Speed', 'Organic Matter']
        x = np.arange(len(features))
        
        # Plot feature values
        plt.bar(x, scaled_features[0], color='skyblue', alpha=0.7, label='Input Features')
        
        # Add predicted moisture line
        plt.axhline(y=predicted_moisture/100, color='red', linestyle='--', 
                   label=f'Predicted Soil Moisture: {predicted_moisture:.1f}%')
        
        # Customize the plot
        plt.title('Soil Moisture Prediction Analysis', fontsize=16, pad=20)
        plt.xlabel('Environmental Features', fontsize=12)
        plt.ylabel('Scaled Values', fontsize=12)
        plt.xticks(x, features, rotation=45)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(fontsize=10)
        
        # Add some annotations
        plt.annotate(f'Predicted Moisture: {predicted_moisture:.1f}%',
                    xy=(0, predicted_moisture/100),
                    xytext=(0.5, predicted_moisture/100 + 0.1),
                    arrowprops=dict(facecolor='red', shrink=0.05))
        
        # Adjust layout
        plt.tight_layout()
        
        # Save plot to bytes
        img = BytesIO()
        plt.savefig(img, format='png', dpi=300, bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return predicted_moisture, plot_url
        
    except Exception as e:
        logger.error(f"Error predicting soil moisture: {str(e)}")
        raise

def create_moisture_gauge(moisture_level):
    """Create a moisture level gauge visualization"""
    # Create figure with polar projection
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(8, 6))
    
    # Configure gauge properties
    ax.set_theta_direction(-1)  # Clockwise
    ax.set_theta_offset(np.pi / 2)  # Start at top
    
    # Define ranges and colors
    ranges = [0, 20, 35, 100]  # Moisture ranges
    colors = ['#dc3545', '#ffc107', '#28a745']  # Red, Yellow, Green
    labels = ['Critical', 'Warning', 'Optimal']
    
    # Create gauge segments
    for i in range(len(ranges)-1):
        # Convert to radians for polar plot
        theta = np.linspace(0, np.pi, 100)
        
        # Create the bar for this range
        ax.fill_between(theta, 
                       ranges[i], ranges[i+1], 
                       color=colors[i], alpha=0.7,
                       label=labels[i])
    
    # Add needle
    needle_angle = np.pi * (1 - moisture_level / 100)  # Convert to radians
    ax.plot([needle_angle, needle_angle], [0, 100], 'k-', linewidth=3, zorder=5)
    
    # Customize appearance
    ax.set_rlim(0, 100)
    ax.set_rticks([0, 20, 35, 100])
    ax.set_rlabel_position(0)
    
    # Only show left half of the plot
    ax.set_thetamin(0)
    ax.set_thetamax(180)
    
    # Add title and legend
    plt.title('Soil Moisture Level', pad=20)
    plt.legend(loc='center left', bbox_to_anchor=(1.2, 0.5))
    
    # Add value text
    plt.text(0.5, -0.1, f'{moisture_level:.1f}%', 
             ha='center', va='center', 
             transform=ax.transAxes,
             fontsize=20, fontweight='bold')
    
    # Adjust layout to prevent text cutoff
    plt.tight_layout()
    
    # Save to bytes
    img = BytesIO()
    plt.savefig(img, format='png', dpi=300, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def create_feature_importance_plot(input_data):
    """Create a feature importance visualization"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data
    features = ['Temperature', 'Humidity', 'Rainfall', 'Wind Speed', 'Organic Matter']
    values = [
        input_data['temperature'],
        input_data['humidity'],
        input_data['rainfall'],
        input_data['wind_speed'],
        input_data['organic_matter']
    ]
    
    # Normalize values for visualization
    normalized_values = np.array(values) / np.max(values)
    
    # Create horizontal bar plot
    bars = ax.barh(features, normalized_values, color='#4CAF50', alpha=0.7)
    
    # Add value labels
    for bar, value in zip(bars, values):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f'{value:.1f}', va='center')
    
    # Customize
    ax.set_xlim(0, 1.1)
    ax.set_title('Input Feature Values', pad=20)
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Save to bytes
    img = BytesIO()
    plt.savefig(img, format='png', dpi=300, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def create_historical_trend(predicted_moisture):
    """Create a historical moisture trend visualization"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Generate sample historical data
    dates = [datetime.now() - timedelta(days=i) for i in range(7, -1, -1)]
    moisture_levels = np.random.normal(predicted_moisture, 5, 8)
    moisture_levels[-1] = predicted_moisture  # Set last point to current prediction
    
    # Create line plot
    ax.plot(dates, moisture_levels, marker='o', linewidth=2, color='#4CAF50')
    
    # Add threshold lines
    ax.axhline(y=35, color='#28a745', linestyle='--', alpha=0.5, label='Optimal')
    ax.axhline(y=20, color='#ffc107', linestyle='--', alpha=0.5, label='Warning')
    
    # Customize
    ax.set_title('Soil Moisture Trend (Last 7 Days)', pad=20)
    ax.set_ylabel('Moisture Level (%)')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend()
    
    # Format x-axis
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%b %d'))
    plt.xticks(rotation=45)
    
    # Save to bytes
    img = BytesIO()
    plt.savefig(img, format='png', dpi=300, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this to a secure secret key

# Configure Gemini API
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-pro')

# Hardcoded user credentials (in a real application, use a database)
USERS = {
    'admin': 'admin123',
    'farmer': 'farmer123'
}

# Load the trained models and scalers
try:
    # Load the classification model for irrigation prediction
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
    
    # Load the regression model for soil moisture prediction
    soil_moisture_model = joblib.load('soil_moisture_model.pkl')
    soil_moisture_scaler = joblib.load('soil_moisture_scaler.pkl')
    
    logger.info("All models and scalers loaded successfully")
except Exception as e:
    logger.error(f"Error loading model files: {str(e)}")
    raise

def create_advanced_features(data):
    """Create advanced features from input data"""
    # Calculate heat index
    data['heat_index'] = 0.5 * (data['temperature'] + 61.0 + ((data['temperature'] - 68.0) * 1.2) + (data['humidity'] * 0.094))
    
    # Calculate evapotranspiration (simplified)
    data['evapotranspiration'] = 0.0023 * (data['temperature'] + 17.8) * np.sqrt(data['temperature'] + 273.2) * (1 - data['humidity']/100)
    
    # Calculate moisture deficit
    data['moisture_deficit'] = 100 - data['soil_moisture']
    
    # Calculate rainfall effect
    data['rainfall_effect'] = data['rainfall'] * (1 - data['humidity']/100)
    
    # Calculate soil health (simplified)
    data['soil_health'] = (data['organic_matter'] * 0.7 + data['soil_moisture'] * 0.3) / 100
    
    # Calculate water holding capacity (simplified)
    data['water_holding_capacity'] = (data['organic_matter'] * 0.5 + data['soil_moisture'] * 0.5) / 100
    
    # Calculate irrigation need index
    data['irrigation_need_index'] = (
        (data['temperature'] * 0.3) +
        (data['moisture_deficit'] * 0.3) +
        (data['evapotranspiration'] * 0.2) +
        ((100 - data['humidity']) * 0.2)
    ) / 100
    
    return data

def calculate_irrigation_recommendations(data):
    """Calculate detailed irrigation recommendations"""
    # Calculate water requirement (mm)
    water_requirement = max(0, (100 - data['soil_moisture'].iloc[0]) * 0.5)
    
    # Calculate duration (minutes)
    duration = int(water_requirement * 2)  # Assuming 0.5mm per minute application rate
    
    # Determine best time based on current hour
    current_hour = datetime.now().hour
    if 5 <= current_hour < 10:
        best_time = "Early Morning (5 AM - 10 AM)"
    elif 16 <= current_hour < 20:
        best_time = "Late Afternoon (4 PM - 8 PM)"
    else:
        best_time = "Early Morning (Recommended)"
    
    # Calculate estimated cost (per hectare)
    estimated_cost = water_requirement * 0.1  # Assuming $0.1 per mm of water
    
    return {
        'water_requirement': round(water_requirement, 2),
        'duration': duration,
        'best_time': best_time,
        'estimated_cost': round(estimated_cost, 2)
    }

def classify_irrigation_schedule(moisture):
    """Classify irrigation schedule based on soil moisture level"""
    if moisture >= 35:
        return {
            'class': 0,
            'label': 'No irrigation needed',
            'description': 'Soil moisture is at optimal levels. No irrigation required at this time.',
            'recommendation': 'Monitor soil moisture levels daily.'
        }
    elif 20 <= moisture < 35:
        return {
            'class': 1,
            'label': 'Irrigation needed soon',
            'description': 'Soil moisture is approaching critical levels. Schedule irrigation within the next 12 hours.',
            'recommendation': 'Plan irrigation for early morning or late afternoon.'
        }
    else:
        return {
            'class': 2,
            'label': 'Irrigate immediately',
            'description': 'Soil moisture is critically low. Immediate irrigation is required.',
            'recommendation': 'Initiate irrigation as soon as possible, preferably during early morning hours.'
        }

@app.route('/')
def index():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username in USERS and USERS[username] == password:
            session['username'] = username
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Invalid username or password')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return jsonify({'error': 'Please log in first'}), 401

    try:
        data = request.get_json()
        app.logger.info(f"Received data: {data}")
        
        # Validate required fields
        required_fields = ['temperature', 'humidity', 'rainfall', 'wind_speed', 'organic_matter']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            app.logger.error(f"Missing fields: {missing_fields}")
            return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400

        # Convert and validate values
        try:
            input_data = {
                'temperature': float(data['temperature']),
                'humidity': float(data['humidity']),
                'rainfall': float(data['rainfall']),
                'wind_speed': float(data['wind_speed']),
                'organic_matter': float(data['organic_matter'])
            }
        except (ValueError, TypeError) as e:
            app.logger.error(f"Value conversion error: {str(e)}")
            return jsonify({'error': 'Invalid input values. Please provide valid numbers.'}), 400

        # Validate ranges
        if not (-50 <= input_data['temperature'] <= 50):
            return jsonify({'error': 'Temperature must be between -50°C and 50°C'}), 400
        if not (0 <= input_data['humidity'] <= 100):
            return jsonify({'error': 'Humidity must be between 0 and 100'}), 400
        if not (0 <= input_data['organic_matter'] <= 100):
            return jsonify({'error': 'Organic matter must be between 0 and 100'}), 400
        if input_data['rainfall'] < 0:
            return jsonify({'error': 'Rainfall cannot be negative'}), 400
        if input_data['wind_speed'] < 0:
            return jsonify({'error': 'Wind speed cannot be negative'}), 400

        # Predict soil moisture and get visualization
        predicted_moisture, regression_plot = predict_soil_moisture(input_data)
        
        # Create additional visualizations
        gauge_plot = create_moisture_gauge(predicted_moisture)
        feature_plot = create_feature_importance_plot(input_data)
        trend_plot = create_historical_trend(predicted_moisture)
        
        # Classify irrigation schedule
        irrigation_schedule = classify_irrigation_schedule(predicted_moisture)

        result = {
            'predicted_soil_moisture': predicted_moisture,
            'regression_plot': regression_plot,
            'gauge_plot': gauge_plot,
            'feature_plot': feature_plot,
            'trend_plot': trend_plot,
            'irrigation_schedule': irrigation_schedule
        }

        app.logger.info(f"Prediction made successfully: {predicted_moisture:.2f}%")
        return jsonify(result)

    except Exception as e:
        app.logger.error(f"Error during prediction: {str(e)}")
        return jsonify({'error': f'An error occurred during prediction: {str(e)}'}), 500

@app.route('/fetch-weather', methods=['POST'])
def fetch_weather():
    try:
        data = request.get_json()
        area = data.get('area')
        region = data.get('region')
        country = data.get('country')
        
        if not all([area, region, country]):
            return jsonify({'error': 'Missing required fields: area, region, and country are required'}), 400
        
        # Get weather data using Gemini
        weather_data = get_weather_data(area, region, country)
        return jsonify(weather_data)
            
    except Exception as e:
        logger.error(f"Error fetching weather data: {str(e)}")
        return jsonify({'error': f'An unexpected error occurred: {str(e)}'}), 500

@app.route('/test-weather-api', methods=['GET'])
def test_weather_api():
    try:
        # Test with a known location (London)
        test_query = "London,UK"
        url = f"https://api.openweathermap.org/data/2.5/weather?q={test_query}&appid={OPENWEATHER_API_KEY}&units=metric"
        
        logger.info(f"Testing API with URL: {url}")
        response = requests.get(url)
        response_data = response.json()
        
        logger.info(f"API Response: {response_data}")
        
        if response.status_code == 200:
            return jsonify({
                'status': 'success',
                'message': 'API key is working correctly',
                'test_data': {
                    'location': test_query,
                    'temperature': response_data['main']['temp'],
                    'humidity': response_data['main']['humidity']
                }
            })
        else:
            error_message = response_data.get('message', 'Unknown error')
            logger.error(f"API test failed: {error_message}")
            return jsonify({
                'status': 'error',
                'message': f'API test failed: {error_message}',
                'status_code': response.status_code,
                'response': response_data
            }), response.status_code
            
    except Exception as e:
        logger.error(f"Error testing API: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Error testing API: {str(e)}',
            'traceback': str(e.__traceback__)
        }), 500

if __name__ == '__main__':
    app.run(debug=True)