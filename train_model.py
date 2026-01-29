"""Train a Random Forest classifier on the Titanic dataset."""

import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib


def load_and_preprocess_data():
    """Load Titanic dataset and preprocess it."""
    # Load dataset from seaborn
    df = sns.load_dataset('titanic')

    # Select features
    features = ['pclass', 'sex', 'age', 'fare', 'sibsp', 'parch']
    target = 'survived'

    # Create working copy
    data = df[features + [target]].copy()

    # Handle missing values
    data['age'] = data['age'].fillna(data['age'].median())
    data['fare'] = data['fare'].fillna(data['fare'].median())

    # Encode categorical features
    data['sex'] = data['sex'].map({'male': 0, 'female': 1})

    return data[features], data[target]


def train_model():
    """Train and save the Random Forest model."""
    print("Loading and preprocessing data...")
    X, y = load_and_preprocess_data()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training Random Forest classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy:.4f}")

    # Save model
    joblib.dump(model, 'model.pkl')
    print("Model saved to model.pkl")

    return model


if __name__ == '__main__':
    train_model()
