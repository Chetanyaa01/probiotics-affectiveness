import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

def load_models_and_data():
    """Load trained models and test data"""
    # Load models
    models = {}
    model_names = ['logistic_regression', 'k-nearest_neighbors', 'decision_tree']
    
    for name in model_names:
        try:
            models[name] = joblib.load(f'models/{name}.pkl')
            print(f"Loaded model: {name}")
        except:
            print(f"Could not load {name}")
    
    # Load scaler
    scaler = joblib.load('models/scaler.pkl')
    
    # Load test data (use full dataset for testing)
    df = pd.read_csv('probiotic_data.csv')
    X = df.drop('effectiveness', axis=1)
    y = df['effectiveness']
    
    return models, scaler, X, y

def comprehensive_testing():
    """Perform comprehensive testing of all models"""
    print("="*60)
    print("COMPREHENSIVE MODEL TESTING")
    print("="*60)
    
    models, scaler, X, y = load_models_and_data()
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*40}")
        print(f"Testing {model_name.upper()}")
        print(f"{'='*40}")
        
        # Scale data for KNN
        if model_name == 'k-nearest_neighbors':
            X_scaled = scaler.transform(X)
            y_pred = model.predict(X_scaled)
            y_pred_proba = model.predict_proba(X_scaled)[:, 1]
        else:
            y_pred = model.predict(X)
            y_pred_proba = model.predict_proba(X)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        roc_auc = roc_auc_score(y, y_pred_proba)
        
        results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
    
    return results

def visualize_results(results):
    """Create visualizations of model performance"""
    
    # Create comparison dataframe
    metrics_df = pd.DataFrame({
        model: {
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1_score'],
            'ROC-AUC': metrics['roc_auc']
        }
        for model, metrics in results.items()
    }).T
    
    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    metrics_df.plot(kind='bar', ax=axes[0])
    axes[0].set_title('Model Performance Comparison')
    axes[0].set_xlabel('Models')
    axes[0].set_ylabel('Score')
    axes[0].legend(loc='lower right')
    axes[0].set_ylim([0, 1])
    axes[0].grid(True, alpha=0.3)
    
    # Heatmap
    sns.heatmap(metrics_df, annot=True, cmap='YlOrRd', fmt='.3f', ax=axes[1])
    axes[1].set_title('Performance Heatmap')
    
    plt.tight_layout()
    plt.savefig('models/test_results_visualization.png', dpi=100)
    plt.show()
    
    # Save metrics to file
    metrics_df.to_csv('models/test_metrics.csv')
    print("\nResults saved to:")
    print("- models/test_metrics.csv")
    print("- models/test_results_visualization.png")

def test_custom_examples():
    """Test models with custom examples"""
    print("\n" + "="*60)
    print("TESTING WITH CUSTOM EXAMPLES")
    print("="*60)
    
    models, scaler, X, y = load_models_and_data()
    
    # Define custom test cases
    test_cases = [
        {
            'name': 'High Effectiveness Case',
            'features': {
                'age_years': 35,
                'dosage_cfu': 9.5,
                'duration_weeks': 10,
                'baseline_health_score': 75,
                'diet_quality_score': 85,
                'stress_level': 30,
                'sleep_quality': 80,
                'exercise_frequency': 5,
                'previous_antibiotic_use': 0,
                'gut_microbiome_diversity': 75
            }
        },
        {
            'name': 'Low Effectiveness Case',
            'features': {
                'age_years': 65,
                'dosage_cfu': 6.0,
                'duration_weeks': 4,
                'baseline_health_score': 40,
                'diet_quality_score': 35,
                'stress_level': 85,
                'sleep_quality': 40,
                'exercise_frequency': 1,
                'previous_antibiotic_use': 1,
                'gut_microbiome_diversity': 35
            }
        },
        {
            'name': 'Borderline Case',
            'features': {
                'age_years': 50,
                'dosage_cfu': 7.5,
                'duration_weeks': 6,
                'baseline_health_score': 55,
                'diet_quality_score': 60,
                'stress_level': 55,
                'sleep_quality': 60,
                'exercise_frequency': 3,
                'previous_antibiotic_use': 0,
                'gut_microbiome_diversity': 55
            }
        }
    ]
    
    for test_case in test_cases:
        print(f"\n{'-'*40}")
        print(f"Case: {test_case['name']}")
        print(f"{'-'*40}")
        
        # Convert to DataFrame
        input_df = pd.DataFrame([test_case['features']])
        
        for model_name, model in models.items():
            if model_name == 'k-nearest_neighbors':
                input_scaled = scaler.transform(input_df)
                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0]
            else:
                prediction = model.predict(input_df)[0]
                probability = model.predict_proba(input_df)[0]
            
            result = "EFFECTIVE" if prediction == 1 else "NOT EFFECTIVE"
            confidence = probability[1] if prediction == 1 else probability[0]
            
            print(f"{model_name.replace('_', ' ').title()}: {result} (Confidence: {confidence:.2%})")

if __name__ == "__main__":
    # Run comprehensive testing
    results = comprehensive_testing()
    
    # Visualize results
    visualize_results(results)
    
    # Test custom examples
    test_custom_examples()