import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

def load_and_prepare_data():
    """Load and prepare the dataset"""
    df = pd.read_csv('probiotic_data.csv')
    
    X = df.drop('effectiveness', axis=1)
    y = df['effectiveness']
    
    return X, y

def train_models():
    """Train multiple models and save them"""
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Load data
    print("Loading data...")
    X, y = load_and_prepare_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10)
    }
    
    results = {}
    
    # Train each model
    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training {name}...")
        
        # Train model
        if name == 'K-Nearest Neighbors':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_train = model.predict(X_train_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_train = model.predict(X_train)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation
        if name == 'K-Nearest Neighbors':
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        else:
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        
        # Store results
        results[name] = {
            'model': model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        # Save model
        model_filename = f"models/{name.lower().replace(' ', '_')}.pkl"
        joblib.dump(model, model_filename)
        
        print(f"Train Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Cross-validation Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(f"Model saved: {model_filename}")
    
    return results, X.columns.tolist()

def save_results(results):
    """Save training results to file"""
    with open('models/training_results.txt', 'w') as f:
        f.write("="*60 + "\n")
        f.write("PROBIOTIC EFFECTIVENESS MODEL TRAINING RESULTS\n")
        f.write("="*60 + "\n\n")
        
        for name, metrics in results.items():
            f.write(f"\n{'='*40}\n")
            f.write(f"MODEL: {name}\n")
            f.write(f"{'='*40}\n")
            f.write(f"Train Accuracy: {metrics['train_accuracy']:.4f}\n")
            f.write(f"Test Accuracy: {metrics['test_accuracy']:.4f}\n")
            f.write(f"CV Score: {metrics['cv_mean']:.4f} (+/- {metrics['cv_std']:.4f})\n")
            f.write(f"\nClassification Report:\n{metrics['classification_report']}\n")
            f.write(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}\n")
    
    print("\nResults saved to models/training_results.txt")

if __name__ == "__main__":
    print("Starting model training...")
    results, feature_names = train_models()
    save_results(results)
    
    # Display best model
    best_model = max(results.items(), key=lambda x: x[1]['test_accuracy'])
    print(f"\n{'='*50}")
    print(f"BEST MODEL: {best_model[0]}")
    print(f"Test Accuracy: {best_model[1]['test_accuracy']:.4f}")
    print(f"Cross-validation Score: {best_model[1]['cv_mean']:.4f}")