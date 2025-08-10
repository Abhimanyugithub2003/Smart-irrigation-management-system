import google.generativeai as genai
import os
from dotenv import load_dotenv
import logging
import json
import random

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Configure Gemini API
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

genai.configure(api_key=GEMINI_API_KEY)

def get_weather_data(area, region, country):
    """
    Get weather data using Gemini API
    """
    try:
        # Initialize the model with the correct name
        model = genai.GenerativeModel('gemini-pro')
        
        # Construct prompt for Gemini with more specific instructions
        prompt = f"""
        You are a weather data generator. Please generate realistic weather data for {area}, {region}, {country}.
        Consider the following:
        1. Temperature should be between 10-35°C for most regions
        2. Humidity should be between 30-90%
        3. Wind speed should be between 0-30 km/h
        4. Rainfall should be between 0-50 mm
        5. Pressure should be between 900-1100 hPa
        6. Cloud coverage should be between 0-100%
        
        Provide the data in this exact JSON format with INTEGER values only (no decimals):
        {{
            "temperature": integer between 10 and 35,
            "humidity": integer between 30 and 90,
            "wind_speed": integer between 0 and 30,
            "rainfall": integer between 0 and 50,
            "pressure": integer between 900 and 1100,
            "clouds": integer between 0 and 100,
            "weather_description": string describing current weather,
            "location": {{
                "name": "{area}",
                "country": "{country}"
            }}
        }}
        
        Make sure all numbers are integers (no decimals) and match typical weather patterns for this region.
        """
        
        logger.info(f"Fetching weather data for: {area}, {region}, {country}")
        
        # Generate content with retry logic
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = model.generate_content(prompt)
                if response and response.text:
                    logger.info(f"Received response from Gemini API: {response.text}")
                    break
            except Exception as e:
                logger.error(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt == max_retries - 1:
                    raise
                continue
        
        if not response or not response.text:
            logger.warning("No response received from Gemini API, using fallback data")
            return generate_fallback_data(area, country)
        
        try:
            # Parse the response from Gemini
            weather_data = json.loads(response.text)
            
            # Convert all numeric values to integers
            numeric_fields = ['temperature', 'humidity', 'wind_speed', 'rainfall', 
                            'pressure', 'clouds']
            for field in numeric_fields:
                if field in weather_data:
                    weather_data[field] = int(weather_data[field])
            
            # Validate the data
            required_fields = ['temperature', 'humidity', 'wind_speed', 'rainfall', 
                             'pressure', 'clouds', 'weather_description', 'location']
            for field in required_fields:
                if field not in weather_data:
                    raise ValueError(f"Missing field in response: {field}")
            
            # Validate numeric fields
            for field in numeric_fields:
                if not isinstance(weather_data[field], int):
                    raise ValueError(f"Field {field} must be an integer")
            
            logger.info(f"Weather data fetched successfully: {weather_data}")
            return weather_data
            
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing JSON response: {str(e)}")
            logger.error(f"Raw response: {response.text}")
            return generate_fallback_data(area, country)
        except Exception as e:
            logger.error(f"Error processing Gemini response: {str(e)}")
            return generate_fallback_data(area, country)
            
    except Exception as e:
        logger.error(f"Error fetching weather data: {str(e)}")
        return generate_fallback_data(area, country)

def generate_fallback_data(area, country):
    """
    Generate fallback weather data with realistic ranges (integer values only)
    """
    logger.info("Generating fallback weather data")
    return {
        "temperature": random.randint(15, 30),
        "humidity": random.randint(40, 80),
        "wind_speed": random.randint(0, 20),
        "rainfall": random.randint(0, 10),
        "pressure": random.randint(950, 1050),
        "clouds": random.randint(0, 100),
        "weather_description": "Partly cloudy with a chance of rain",
        "location": {
            "name": area,
            "country": country
        }
    } 