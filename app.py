"""
Flask web application for Titanic survival prediction.
"""

import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the trained model
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    model = None
    print("Warning: model.pkl not found. Run train_model.py first.")


@app.route('/')
def index():
    """Render the prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Process form data and return prediction."""
    if model is None:
        return render_template('index.html', error="Model not loaded. Please run train_model.py first.")

    try:
        # Get form data
        pclass = int(request.form['pclass'])
        sex = request.form['sex']
        age = float(request.form['age']) if request.form['age'] else 30.0
        sibsp = int(request.form['sibsp'])
        parch = int(request.form['parch'])
        fare = float(request.form['fare']) if request.form['fare'] else 32.0
        embarked = request.form['embarked']

        # Validate inputs
        if pclass not in [1, 2, 3]:
            raise ValueError("Passenger class must be 1, 2, or 3")
        if age < 0 or age > 120:
            raise ValueError("Age must be between 0 and 120")
        if sibsp < 0 or parch < 0:
            raise ValueError("Family members cannot be negative")
        if fare < 0:
            raise ValueError("Fare cannot be negative")

        # Encode categorical variables (must match training encoding)
        sex_encoded = 0 if sex == 'male' else 1
        embarked_map = {'C': 0, 'Q': 1, 'S': 2}
        embarked_encoded = embarked_map.get(embarked, 2)

        # Create feature array in same order as training: pclass, sex, age, sibsp, parch, fare, embarked
        features = np.array([[pclass, sex_encoded, age, sibsp, parch, fare, embarked_encoded]])

        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        result = {
            'survived': bool(prediction),
            'survival_prob': probability[1] * 100,
            'death_prob': probability[0] * 100
        }

        # Input summary for display
        input_summary = {
            'Passenger Class': f"{pclass}{'st' if pclass == 1 else 'nd' if pclass == 2 else 'rd'} Class",
            'Sex': sex.capitalize(),
            'Age': f"{age:.0f}" if age == int(age) else f"{age:.1f}",
            'Siblings/Spouses': str(sibsp),
            'Parents/Children': str(parch),
            'Fare': f"${fare:.2f}",
            'Embarked': {'C': 'Cherbourg', 'Q': 'Queenstown', 'S': 'Southampton'}.get(embarked, embarked)
        }

        return render_template('result.html', **result, input_summary=input_summary)

    except ValueError as e:
        return render_template('index.html', error=str(e))
    except Exception as e:
        return render_template('index.html', error=f"An error occurred: {str(e)}")


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
