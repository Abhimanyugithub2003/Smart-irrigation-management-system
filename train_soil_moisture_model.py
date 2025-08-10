import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_and_preprocess_data():
    """Load and preprocess the dataset for soil moisture prediction"""
    try:
        # Load the dataset
        # Note: You'll need to replace this with your actual dataset
        # The dataset should contain columns: temperature, humidity, rainfall, wind_speed, organic_matter, soil_moisture
        df = pd.read_csv('soil_moisture_data.csv')
        
        # Separate features and target
        X = df[['temperature', 'humidity', 'rainfall', 'wind_speed', 'organic_matter']]
        y = df['soil_moisture']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        return X_train, X_test, y_train, y_test
        
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise

def train_model(X_train, X_test, y_train, y_test):
    """Train the Random Forest regression model"""
    try:
        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Initialize and train the model
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        logger.info(f"Model trained successfully")
        logger.info(f"Mean Squared Error: {mse:.2f}")
        logger.info(f"R2 Score: {r2:.2f}")
        
        return model, scaler
        
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        raise

def save_model(model, scaler):
    """Save the trained model and scaler"""
    try:
        joblib.dump(model, 'soil_moisture_model.pkl')
        joblib.dump(scaler, 'soil_moisture_scaler.pkl')
        logger.info("Model and scaler saved successfully")
    except Exception as e:
        logger.error(f"Error saving model: {str(e)}")
        raise

def main():
    """Main function to train and save the model"""
    try:
        # Load and preprocess data
        X_train, X_test, y_train, y_test = load_and_preprocess_data()
        
        # Train the model
        model, scaler = train_model(X_train, X_test, y_train, y_test)
        
        # Save the model and scaler
        save_model(model, scaler)
        
    except Exception as e:
        logger.error(f"Error in main function: {str(e)}")
        raise

if __name__ == "__main__":
    main() 