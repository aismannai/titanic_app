"""
Flask Web Application for Titanic Survival Prediction

This module provides a web interface for predicting passenger survival
using a trained machine learning model.
"""

import pickle
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)


def preprocess_input(form_data):
    """Convert form data to DataFrame matching training format."""
    data = {
        'Pclass': [int(form_data['pclass'])],
        'Sex': [form_data['sex']],
        'Age': [float(form_data['age']) if form_data['age'] else None],
        'SibSp': [int(form_data['sibsp'])],
        'Parch': [int(form_data['parch'])],
        'Fare': [float(form_data['fare']) if form_data['fare'] else None],
        'Embarked': [form_data['embarked']]
    }
    return pd.DataFrame(data)


@app.route('/')
def index():
    """Display the input form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Process form submission and return prediction."""
    # Get form data
    input_df = preprocess_input(request.form)

    # Make prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    # Prepare result
    survived = bool(prediction)
    survival_prob = probability[1] * 100
    death_prob = probability[0] * 100

    # Get input summary for display
    input_summary = {
        'Passenger Class': request.form['pclass'],
        'Sex': request.form['sex'].capitalize(),
        'Age': request.form['age'] if request.form['age'] else 'Not provided',
        'Siblings/Spouses': request.form['sibsp'],
        'Parents/Children': request.form['parch'],
        'Fare': f"${request.form['fare']}" if request.form['fare'] else 'Not provided',
        'Embarked': {'C': 'Cherbourg', 'Q': 'Queenstown', 'S': 'Southampton'}.get(
            request.form['embarked'], request.form['embarked']
        )
    }

    return render_template(
        'result.html',
        survived=survived,
        survival_prob=survival_prob,
        death_prob=death_prob,
        input_summary=input_summary
    )


if __name__ == '__main__':
    app.run(debug=True)
