"""
Titanic survival prediction model training script.
Loads the Titanic dataset, preprocesses features, and trains a Random Forest classifier.
"""

import pickle
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def load_and_preprocess_data():
    """Load Titanic dataset and preprocess features."""
    # Load dataset from seaborn
    df = sns.load_dataset('titanic')

    # Select features
    features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
    target = 'survived'

    # Create working copy
    data = df[features + [target]].copy()

    # Handle missing values
    data['age'] = data['age'].fillna(data['age'].median())
    data['fare'] = data['fare'].fillna(data['fare'].median())
    data['embarked'] = data['embarked'].fillna(data['embarked'].mode()[0])

    # Encode categorical variables
    data['sex'] = data['sex'].map({'male': 0, 'female': 1})
    data['embarked'] = data['embarked'].map({'C': 0, 'Q': 1, 'S': 2})

    X = data[features]
    y = data[target]

    return X, y


def train_model():
    """Train and save the Random Forest classifier."""
    print("Loading and preprocessing data...")
    X, y = load_and_preprocess_data()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Did not survive', 'Survived']))

    # Save model
    model_path = 'model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {model_path}")

    return model


if __name__ == '__main__':
    train_model()
