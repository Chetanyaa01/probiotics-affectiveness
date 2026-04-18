import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Probiotic Effectiveness Predictor",
    page_icon="🦠",
    layout="wide"
)

# Load models and scaler
@st.cache_resource
def load_models():
    models = {}
    model_names = ['logistic_regression', 'k-nearest_neighbors', 'decision_tree']
    
    for name in model_names:
        try:
            models[name] = joblib.load(f'models/{name}.pkl')
        except:
            st.error(f"Could not load {name}. Please run model_train.py first.")
            return None
    
    scaler = joblib.load('models/scaler.pkl')
    return models, scaler

def create_input_section():
    """Create input widgets for user data"""
    st.sidebar.header("📊 Patient Information")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        age = st.number_input("Age (years)", 18, 90, 45)
        dosage = st.slider("Probiotic Dosage (log CFU)", 5.0, 10.0, 7.5, 0.1)
        duration = st.slider("Treatment Duration (weeks)", 4, 12, 8)
        baseline_health = st.slider("Baseline Health Score", 0, 100, 60)
        diet_quality = st.slider("Diet Quality Score", 0, 100, 65)
    
    with col2:
        stress = st.slider("Stress Level", 0, 100, 50)
        sleep_quality = st.slider("Sleep Quality", 0, 100, 65)
        exercise = st.slider("Exercise (days/week)", 0, 7, 3)
        antibiotic_use = st.selectbox("Previous Antibiotic Use", ["No", "Yes"])
        gut_diversity = st.slider("Gut Microbiome Diversity", 0, 100, 60)
    
    # Create feature dictionary
    features = {
        'age_years': age,
        'dosage_cfu': dosage,
        'duration_weeks': duration,
        'baseline_health_score': baseline_health,
        'diet_quality_score': diet_quality,
        'stress_level': stress,
        'sleep_quality': sleep_quality,
        'exercise_frequency': exercise,
        'previous_antibiotic_use': 1 if antibiotic_use == "Yes" else 0,
        'gut_microbiome_diversity': gut_diversity
    }
    
    return features

def predict_effectiveness(models, scaler, features):
    """Make predictions using all models"""
    input_df = pd.DataFrame([features])
    
    predictions = {}
    probabilities = {}
    
    for name, model in models.items():
        if name == 'k-nearest_neighbors':
            input_scaled = scaler.transform(input_df)
            pred = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0]
        else:
            pred = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0]
        
        predictions[name] = pred
        probabilities[name] = prob
    
    return predictions, probabilities

def create_gauge_chart(probability, title):
    """Create a gauge chart for probability visualization"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = probability * 100,
        title = {'text': title},
        domain = {'x': [0, 1], 'y': [0, 1]},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "lightgray"},
                {'range': [30, 70], 'color': "gray"},
                {'range': [70, 100], 'color': "darkgray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(height=250)
    return fig

def main():
    st.title("🦠 Probiotic Effectiveness Prediction System")
    st.markdown("""
    ### Predict the effectiveness of probiotic treatment for patients
    This system uses multiple machine learning models to predict whether a probiotic treatment 
    will be effective based on patient characteristics and lifestyle factors.
    """)
    
    # Load models
    models_scaler = load_models()
    if models_scaler is None:
        st.stop()
    
    models, scaler = models_scaler
    
    # Create input section
    features = create_input_section()
    
    # Make prediction button
    if st.sidebar.button("🔮 Predict Effectiveness", type="primary"):
        with st.spinner("Analyzing patient data..."):
            predictions, probabilities = predict_effectiveness(models, scaler, features)
        
        # Display results
        st.header("📈 Prediction Results")
        
        # Create columns for different views
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Model Predictions")
            
            # Create comparison dataframe
            results_df = pd.DataFrame({
                'Model': ['Logistic Regression', 'K-Nearest Neighbors', 'Decision Tree'],
                'Prediction': ['✅ Effective' if predictions['logistic_regression'] == 1 else '❌ Not Effective',
                              '✅ Effective' if predictions['k-nearest_neighbors'] == 1 else '❌ Not Effective',
                              '✅ Effective' if predictions['decision_tree'] == 1 else '❌ Not Effective'],
                'Probability': [f"{probabilities['logistic_regression'][1]:.1%}" if predictions['logistic_regression'] == 1 else f"{probabilities['logistic_regression'][0]:.1%}",
                               f"{probabilities['k-nearest_neighbors'][1]:.1%}" if predictions['k-nearest_neighbors'] == 1 else f"{probabilities['k-nearest_neighbors'][0]:.1%}",
                               f"{probabilities['decision_tree'][1]:.1%}" if predictions['decision_tree'] == 1 else f"{probabilities['decision_tree'][0]:.1%}"]
            })
            
            st.dataframe(results_df, use_container_width=True)
            
            # Consensus prediction
            consensus = sum(predictions.values()) / len(predictions)
            st.markdown("---")
            if consensus >= 0.5:
                st.success(f"### 🎯 Consensus: Probiotic Treatment Likely Effective ({consensus*100:.0f}% of models agree)")
            else:
                st.error(f"### 🎯 Consensus: Probiotic Treatment Likely Not Effective ({consensus*100:.0f}% of models agree)")
        
        with col2:
            st.subheader("Feature Impact")
            # Display key factors
            st.info(f"""
            **Key Patient Factors:**
            - Age: {features['age_years']} years
            - Dosage: {features['dosage_cfu']:.1f} log CFU
            - Diet Quality: {features['diet_quality_score']}/100
            - Gut Diversity: {features['gut_microbiome_diversity']}/100
            """)
        
        # Display gauge charts
        st.subheader("Probability Visualization")
        gauge_cols = st.columns(3)
        
        for idx, (model_name, prob) in enumerate(probabilities.items()):
            model_display = model_name.replace('_', ' ').title()
            prob_value = prob[1]  # Probability of effectiveness
            with gauge_cols[idx]:
                fig = create_gauge_chart(prob_value, model_display)
                st.plotly_chart(fig, use_container_width=True)
        
        # Display patient summary
        with st.expander("📋 Detailed Patient Profile"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Demographics & Treatment**")
                st.write(f"- Age: {features['age_years']} years")
                st.write(f"- Probiotic Dosage: {features['dosage_cfu']:.1f} log CFU")
                st.write(f"- Treatment Duration: {features['duration_weeks']} weeks")
                st.write(f"- Previous Antibiotic Use: {'Yes' if features['previous_antibiotic_use'] == 1 else 'No'}")
            
            with col2:
                st.write("**Lifestyle & Health Metrics**")
                st.write(f"- Baseline Health: {features['baseline_health_score']}/100")
                st.write(f"- Diet Quality: {features['diet_quality_score']}/100")
                st.write(f"- Stress Level: {features['stress_level']}/100")
                st.write(f"- Sleep Quality: {features['sleep_quality']}/100")
                st.write(f"- Exercise: {features['exercise_frequency']} days/week")
                st.write(f"- Gut Diversity: {features['gut_microbiome_diversity']}/100")
    
    # Model information section
    with st.expander("ℹ️ About the Models"):
        st.markdown("""
        ### Machine Learning Models Used:
        
        1. **Logistic Regression**: A statistical model that estimates the probability of probiotic effectiveness based on linear relationships between features.
        
        2. **K-Nearest Neighbors (KNN)**: A non-parametric method that classifies based on similarity to historical cases.
        
        3. **Decision Tree**: A tree-based model that makes predictions by learning simple decision rules from the data features.
        
        ### How to Interpret Results:
        - **Effective**: The model predicts that probiotic treatment will likely improve the patient's condition
        - **Not Effective**: The model predicts that probiotic treatment may not provide significant benefits
        - **Probability**: The confidence level of the prediction (higher is better)
        
        ### Important Notes:
        - This is a demonstration system using synthetic data
        - Always consult with healthcare professionals for medical decisions
        - Results should be considered as supportive information only
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("🦠 **Probiotic Effectiveness Predictor** | Powered by Machine Learning")

if __name__ == "__main__":
    main()
    