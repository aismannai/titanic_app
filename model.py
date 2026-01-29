"""
Titanic Survival Prediction Model Training

This module loads the Titanic dataset, preprocesses features,
trains a Logistic Regression classifier, and saves the model.
"""

import pickle
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer


def load_and_preprocess_data():
    """Load Titanic dataset and prepare features."""
    # Load dataset from seaborn
    df = sns.load_dataset('titanic')

    # Select features
    features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
    X = df[features].copy()
    y = df['survived'].copy()

    # Rename columns to match expected format
    X.columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

    return X, y


def create_preprocessor():
    """Create preprocessing pipeline for features."""
    # Numeric features
    numeric_features = ['Age', 'Fare', 'SibSp', 'Parch', 'Pclass']
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical features
    categorical_features = ['Sex', 'Embarked']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])

    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def train_model():
    """Train and return the model pipeline."""
    print("Loading Titanic dataset...")
    X, y = load_and_preprocess_data()

    print(f"Dataset shape: {X.shape}")
    print(f"Features: {list(X.columns)}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create full pipeline
    preprocessor = create_preprocessor()
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])

    # Train model
    print("Training Logistic Regression model...")
    model.fit(X_train, y_train)

    # Evaluate
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Training accuracy: {train_score:.4f}")
    print(f"Test accuracy: {test_score:.4f}")

    return model


def save_model(model, filepath='model.pkl'):
    """Save trained model to file."""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")


if __name__ == '__main__':
    model = train_model()
    save_model(model)
    print("Model training complete!")
