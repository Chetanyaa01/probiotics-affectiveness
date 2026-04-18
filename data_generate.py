import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import random

def generate_probiotic_data(n_samples=5000):
    """
    Generate synthetic probiotic effectiveness dataset
    """
    np.random.seed(42)
    random.seed(42)
    
    # Generate base features
    n_features = 10
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=7,
        n_redundant=2,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Create DataFrame with meaningful feature names
    feature_names = [
        'age_years',
        'dosage_cfu',  # Colony Forming Units (log scale)
        'duration_weeks',
        'baseline_health_score',
        'diet_quality_score',
        'stress_level',
        'sleep_quality',
        'exercise_frequency',
        'previous_antibiotic_use',
        'gut_microbiome_diversity'
    ]
    
    df = pd.DataFrame(X, columns=feature_names)
    
    # Convert columns to realistic ranges
    df['age_years'] = np.clip(df['age_years'] * 15 + 40, 18, 90)
    df['dosage_cfu'] = np.clip(df['dosage_cfu'] * 3 + 7, 5, 10)  # log scale 10^5 to 10^10
    df['duration_weeks'] = np.clip(df['duration_weeks'] * 6 + 4, 4, 12)
    df['baseline_health_score'] = np.clip(df['baseline_health_score'] * 5 + 50, 0, 100)
    df['diet_quality_score'] = np.clip(df['diet_quality_score'] * 5 + 50, 0, 100)
    df['stress_level'] = np.clip(df['stress_level'] * 5 + 50, 0, 100)
    df['sleep_quality'] = np.clip(df['sleep_quality'] * 5 + 50, 0, 100)
    df['exercise_frequency'] = np.clip(df['exercise_frequency'] * 5 + 3, 0, 7)  # days per week
    df['previous_antibiotic_use'] = (df['previous_antibiotic_use'] > 0).astype(int)
    df['gut_microbiome_diversity'] = np.clip(df['gut_microbiome_diversity'] * 5 + 50, 0, 100)
    
    # Target variable: 1 = Effective, 0 = Not Effective
    effectiveness = y
    
    # Add some realistic patterns
    # Higher effectiveness with higher dosage, better diet, etc.
    effectiveness = effectiveness | (
        (df['dosage_cfu'] > 8.5) & 
        (df['diet_quality_score'] > 70) & 
        (df['gut_microbiome_diversity'] > 60)
    ).astype(int)
    
    # Ensure binary classification
    effectiveness = (effectiveness > 0).astype(int)
    
    df['effectiveness'] = effectiveness
    
    return df

def save_data():
    """Generate and save the dataset"""
    print("Generating probiotic effectiveness dataset...")
    df = generate_probiotic_data(5000)
    
    # Save to CSV
    df.to_csv('probiotic_data.csv', index=False)
    print(f"Dataset saved: probiotic_data.csv")
    print(f"Shape: {df.shape}")
    print(f"Features: {list(df.columns[:-1])}")
    print(f"Target distribution:\n{df['effectiveness'].value_counts()}")
    print(f"\nSample data:")
    print(df.head())
    
    return df

if __name__ == "__main__":
    df = save_data()