from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load("animal_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            float(request.form['weight']),
            float(request.form['height']),
            float(request.form['ear_length']),
            float(request.form['tail_length']),
            float(request.form['sound_frequency']),
            float(request.form['speed']),
            float(request.form['teeth_count']),
            float(request.form['foot_length']),
            float(request.form['hind_leg_length'])
        ]

        prediction = model.predict([features])[0]
        return render_template('index.html', result=f"The animal is most likely a {prediction}")
    except Exception as e:
        return render_template('index.html', result=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
