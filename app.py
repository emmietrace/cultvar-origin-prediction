import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import joblib
import os

app = Flask(__name__)

# Load Pipeline Robustly
model_path = os.path.join('model', 'wine_cultivar_model.pkl')

try:
    model_pipeline = joblib.load(model_path)
except FileNotFoundError:
    model_pipeline = None
    print(f"Error: Model pipeline not found at {model_path}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/', methods=['POST'])
def predict():
    if not model_pipeline:
        return render_template('index.html', prediction_text="System Error: AI Model is offline.")

    try:
        # 1. Get Inputs & Validate
        try:
            # Inputs must match the training feature names exactly
            features = {
                'alcohol': [float(request.form['alcohol'])],
                'flavanoids': [float(request.form['flavanoids'])],
                'color_intensity': [float(request.form['color_intensity'])],
                'hue': [float(request.form['hue'])],
                'proline': [float(request.form['proline'])],
                'magnesium': [float(request.form['magnesium'])]
            }
        except ValueError:
            return render_template('index.html', prediction_text="Input Error: Please ensure all fields contain valid numbers.")

        # 2. Create DataFrame
        input_df = pd.DataFrame(features)

        # 3. Predict
        prediction = model_pipeline.predict(input_df)
        prob = model_pipeline.predict_proba(input_df)[0][prediction[0]]

        # 4. Map Result
        # The target values are 0, 1, 2. We map them to user-friendly names.
        classes = {0: "Cultivar 1 (Barolo)", 1: "Cultivar 2 (Grignolino)", 2: "Cultivar 3 (Barbera)"}
        result_text = classes.get(prediction[0], "Unknown Cultivar")
        
        confidence = f"{prob*100:.1f}% Confidence"

        return render_template('index.html', 
                             prediction_text=result_text, 
                             confidence_text=confidence,
                             result_class="success")

    except Exception as e:
        print(f"Server Error: {e}")
        return render_template('index.html', prediction_text="An unexpected error occurred.")

if __name__ == "__main__":
    app.run(debug=False, host='0.0.0.0')
