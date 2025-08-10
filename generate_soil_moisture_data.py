import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_data(num_samples=1000):
    """Generate synthetic soil moisture data with realistic patterns"""
    np.random.seed(42)
    
    # Generate base features
    data = {
        'temperature': np.random.normal(25, 5, num_samples),  # Mean 25°C, std 5°C
        'humidity': np.random.normal(60, 15, num_samples),    # Mean 60%, std 15%
        'rainfall': np.random.exponential(5, num_samples),    # Exponential distribution for rainfall
        'wind_speed': np.random.gamma(2, 2, num_samples),     # Gamma distribution for wind speed
        'organic_matter': np.random.normal(3, 1, num_samples) # Mean 3%, std 1%
    }
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Ensure realistic ranges
    df['temperature'] = df['temperature'].clip(-10, 45)  # Realistic temperature range
    df['humidity'] = df['humidity'].clip(0, 100)         # Humidity between 0-100%
    df['rainfall'] = df['rainfall'].clip(0, 100)         # Rainfall between 0-100mm
    df['wind_speed'] = df['wind_speed'].clip(0, 50)      # Wind speed between 0-50 km/h
    df['organic_matter'] = df['organic_matter'].clip(0, 10)  # Organic matter between 0-10%
    
    # Generate soil moisture based on realistic relationships
    # Base moisture from rainfall (0-50% contribution)
    base_moisture = df['rainfall'] * 0.5
    
    # Adjust for temperature (higher temp = more evaporation, 0.5-1.5 factor)
    temp_factor = 1.5 - (df['temperature'] / 50)
    
    # Adjust for humidity (0.5-1.5 factor)
    humidity_factor = 0.5 + (df['humidity'] / 100)
    
    # Adjust for wind speed (0.5-1 factor)
    wind_factor = 1 - (df['wind_speed'] / 100)
    
    # Adjust for organic matter (1-2 factor)
    organic_factor = 1 + (df['organic_matter'] / 10)
    
    # Calculate soil moisture (range 10-80%)
    df['soil_moisture'] = 10 + (base_moisture * temp_factor * humidity_factor * wind_factor * organic_factor)
    
    # Add some noise
    noise = np.random.normal(0, 5, num_samples)
    df['soil_moisture'] += noise
    
    # Ensure soil moisture stays within realistic range (10-80%)
    df['soil_moisture'] = df['soil_moisture'].clip(10, 80)
    
    # Round values for better readability
    df = df.round(2)
    
    return df

def main():
    """Generate and save the synthetic dataset"""
    try:
        # Generate 1000 samples
        df = generate_synthetic_data(1000)
        
        # Save to CSV
        df.to_csv('soil_moisture_data.csv', index=False)
        print("Dataset generated and saved successfully!")
        print("\nDataset Statistics:")
        print(df.describe())
        
    except Exception as e:
        print(f"Error generating dataset: {str(e)}")

if __name__ == "__main__":
    main() 