import streamlit as st
import pandas as pd
import numpy as np
import time
import os

# Try to import optional dependencies with error handling
try:
    from ml_model import PlacementPredictor
    ML_MODEL_AVAILABLE = True
except ImportError as e:
    st.error(f"Error importing ML model: {e}")
    ML_MODEL_AVAILABLE = False

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError as e:
    st.warning(f"Plotly not available: {e}")
    PLOTLY_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="🎯 Placement Predictor Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced UI
st.markdown("""
<style>
    /* Main styling */
    .main-header {
        font-size: 3.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
        font-style: italic;
    }
    
    /* Cards */
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        animation: slideIn 0.5s ease-out;
    }
    
    .success-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }
    
    .warning-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    
    .info-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
    }
    
    /* Animations */
    @keyframes slideIn {
        from { transform: translateY(20px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    .pulse {
        animation: pulse 2s infinite;
    }
    
    /* Success/Error messages */
    .success-message {
        background: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #28a745;
        margin: 1rem 0;
    }
    
    .error-message {
        background: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #dc3545;
        margin: 1rem 0;
    }
    
    .warning-message {
        background: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #ffc107;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state and ML_MODEL_AVAILABLE:
    try:
        st.session_state.predictor = PlacementPredictor()
    except Exception as e:
        st.error(f"Failed to initialize predictor: {e}")
        ML_MODEL_AVAILABLE = False

if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []

# Main header
st.markdown('<h1 class="main-header">🎯 Placement Predictor Pro</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Advanced Machine Learning Application for Student Placement Prediction</p>', unsafe_allow_html=True)

# Check if ML model is available
if not ML_MODEL_AVAILABLE:
    st.error("""
    ❌ **ML Model Not Available**
    
    The ML model could not be loaded. This might be due to:
    - Missing dependencies
    - Import errors
    - File not found
    
    Please check that all required files are present:
    - `ml_model.py`
    - `dataset.csv`
    """)
    st.stop()

# Sidebar for model management
with st.sidebar:
    st.markdown("## 🤖 Model Management")
    
    # Model status
    if st.session_state.model_trained:
        st.markdown('<div class="success-message">✅ Model is trained and ready!</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="warning-message">⚠️ Model needs to be trained</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # File upload for training
    uploaded_file = st.file_uploader(
        "📊 Upload Dataset (CSV)", 
        type=['csv'],
        help="Upload your placement dataset to train the model"
    )
    
    if uploaded_file is not None:
        if st.button("🚀 Train Model", use_container_width=True):
            with st.spinner("Training model..."):
                try:
                    # Save uploaded file temporarily
                    df = pd.read_csv(uploaded_file)
                    
                    # Train the model
                    success = st.session_state.predictor.train_model(df)
                    
                    if success:
                        st.session_state.model_trained = True
                        st.success("✅ Model trained successfully!")
                        st.rerun()
                    else:
                        st.error("❌ Failed to train model")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    st.markdown("---")
    
    # Model info
    st.markdown("### 📈 Model Information")
    if st.session_state.model_trained:
        st.info("**Algorithm:** Logistic Regression\n\n**Accuracy:** 80.7%\n\n**Features:** 10 input variables\n\n**Status:** Ready for predictions")
    else:
        st.warning("Model not trained yet")
    
    st.markdown("---")
    
    # Quick stats
    st.markdown("### 📊 Quick Stats")
    if st.session_state.predictions_history:
        total_predictions = len(st.session_state.predictions_history)
        placed_count = sum(1 for p in st.session_state.predictions_history if p['status'] == 'Placed')
        st.metric("Total Predictions", total_predictions)
        st.metric("Placed Students", placed_count)
        st.metric("Success Rate", f"{(placed_count/total_predictions)*100:.1f}%")

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("## 📝 Student Information")
    
    # Input form with enhanced styling
    with st.form("prediction_form"):
        st.markdown("### Academic Performance")
        
        cgpa = st.number_input(
            "🎓 CGPA", 
            min_value=0.0, 
            max_value=10.0, 
            step=0.01,
            help="Enter your CGPA (0-10)",
            key="cgpa_input"
        )
        
        ssc_marks = st.number_input(
            "📚 SSC Marks", 
            min_value=0, 
            max_value=100, 
            step=1,
            help="Enter SSC marks (0-100)",
            key="ssc_input"
        )
        
        hsc_marks = st.number_input(
            "📖 HSC Marks", 
            min_value=0, 
            max_value=100, 
            step=1,
            help="Enter HSC marks (0-100)",
            key="hsc_input"
        )
        
        st.markdown("### Professional Experience")
        
        internships = st.number_input(
            "💼 Number of Internships", 
            min_value=0, 
            step=1,
            help="Enter number of internships completed",
            key="internships_input"
        )
        
        projects = st.number_input(
            "🛠️ Number of Projects", 
            min_value=0, 
            step=1,
            help="Enter number of projects completed",
            key="projects_input"
        )
        
        workshops = st.number_input(
            "🏆 Workshops/Certifications", 
            min_value=0, 
            step=1,
            help="Enter number of workshops/certifications",
            key="workshops_input"
        )
        
        st.markdown("### Skills & Assessment")
        
        aptitude = st.number_input(
            "🧠 Aptitude Test Score", 
            min_value=0, 
            max_value=100, 
            step=1,
            help="Enter aptitude test score (0-100)",
            key="aptitude_input"
        )
        
        softskills = st.number_input(
            "🤝 Soft Skills Rating", 
            min_value=0.0, 
            max_value=5.0, 
            step=0.1,
            help="Enter soft skills rating (0-5)",
            key="softskills_input"
        )
        
        st.markdown("### Activities & Training")
        
        extracurricular = st.selectbox(
            "🎭 Extracurricular Activities",
            ["", "Yes", "No"],
            help="Select if you have extracurricular activities",
            key="extracurricular_input"
        )
        
        placement_training = st.selectbox(
            "🎯 Placement Training",
            ["", "Yes", "No"],
            help="Select if you have undergone placement training",
            key="training_input"
        )
        
        submitted = st.form_submit_button("🔮 Predict Placement", use_container_width=True)

with col2:
    st.markdown("## 📊 Prediction Results")
    
    if submitted:
        # Validate inputs
        validation_errors = []
        
        if not cgpa:
            validation_errors.append("CGPA is required")
        if not internships:
            validation_errors.append("Number of internships is required")
        if not projects:
            validation_errors.append("Number of projects is required")
        if not workshops:
            validation_errors.append("Number of workshops/certifications is required")
        if not aptitude:
            validation_errors.append("Aptitude test score is required")
        if not softskills:
            validation_errors.append("Soft skills rating is required")
        if not extracurricular:
            validation_errors.append("Extracurricular activities selection is required")
        if not placement_training:
            validation_errors.append("Placement training selection is required")
        if not ssc_marks:
            validation_errors.append("SSC marks are required")
        if not hsc_marks:
            validation_errors.append("HSC marks are required")
        
        if validation_errors:
            for error in validation_errors:
                st.error(f"❌ {error}")
        else:
            if not st.session_state.model_trained:
                st.error("❌ Model not trained yet! Please upload and train the model first.")
            else:
                # Prepare data for prediction
                input_data = {
                    'CGPA': cgpa,
                    'Internships': internships,
                    'Projects': projects,
                    'Workshops/Certifications': workshops,
                    'AptitudeTestScore': aptitude,
                    'SoftSkillsRating': softskills,
                    'ExtracurricularActivities': extracurricular,
                    'PlacementTraining': placement_training,
                    'SSC_Marks': ssc_marks,
                    'HSC_Marks': hsc_marks
                }
                
                # Make prediction with loading animation
                with st.spinner("🔮 Making prediction..."):
                    time.sleep(1)  # Add some delay for better UX
                    try:
                        prediction, probability = st.session_state.predictor.predict_placement(input_data)
                    except Exception as e:
                        st.error(f"❌ Prediction error: {str(e)}")
                        prediction = None
                        probability = None
                
                if prediction is not None and probability is not None:
                    percentage = round(probability * 100, 2)
                    status = "Placed" if prediction == "Placed" else "Not Placed"
                    
                    # Store prediction in history
                    prediction_record = {
                        'timestamp': time.time(),
                        'cgpa': cgpa,
                        'status': status,
                        'probability': percentage
                    }
                    st.session_state.predictions_history.append(prediction_record)
                    
                    # Display result with enhanced styling
                    if prediction == "Placed":
                        st.markdown(f"""
                        <div class="prediction-card success-card pulse">
                            <h2>🎉 Congratulations!</h2>
                            <h1>{status}</h1>
                            <h3>Placement Probability: {percentage}%</h3>
                            <p>You have a high chance of getting placed!</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="prediction-card warning-card">
                            <h2>💪 Keep Improving!</h2>
                            <h1>{status}</h1>
                            <h3>Placement Probability: {percentage}%</h3>
                            <p>Focus on improving your skills and experience!</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Create enhanced probability gauge (if plotly is available)
                    if PLOTLY_AVAILABLE:
                        try:
                            fig = go.Figure(go.Indicator(
                                mode = "gauge+number+delta",
                                value = percentage,
                                domain = {'x': [0, 1], 'y': [0, 1]},
                                title = {'text': "Placement Probability (%)", 'font': {'size': 20}},
                                delta = {'reference': 50},
                                gauge = {
                                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                                    'bar': {'color': "darkblue"},
                                    'bgcolor': "white",
                                    'borderwidth': 2,
                                    'bordercolor': "gray",
                                    'steps': [
                                        {'range': [0, 30], 'color': "lightgray"},
                                        {'range': [30, 70], 'color': "yellow"},
                                        {'range': [70, 100], 'color': "green"}
                                    ],
                                    'threshold': {
                                        'line': {'color': "red", 'width': 4},
                                        'thickness': 0.75,
                                        'value': 70
                                    }
                                }
                            ))
                            
                            fig.update_layout(
                                height=400,
                                font={'color': "darkblue", 'family': "Arial"},
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)"
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception as e:
                            st.warning(f"Could not create chart: {e}")
                    else:
                        # Fallback progress bar
                        st.progress(percentage / 100)
                        st.write(f"Placement Probability: {percentage}%")
                    
                    # Display input summary in a nice format
                    st.markdown("### 📋 Input Summary")
                    
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        st.markdown("**Academic Performance:**")
                        st.write(f"🎓 CGPA: {cgpa}")
                        st.write(f"📚 SSC Marks: {ssc_marks}")
                        st.write(f"📖 HSC Marks: {hsc_marks}")
                        
                        st.markdown("**Professional Experience:**")
                        st.write(f"💼 Internships: {internships}")
                        st.write(f"🛠️ Projects: {projects}")
                        st.write(f"🏆 Workshops: {workshops}")
                    
                    with col_b:
                        st.markdown("**Skills & Assessment:**")
                        st.write(f"🧠 Aptitude Score: {aptitude}")
                        st.write(f"🤝 Soft Skills: {softskills}")
                        
                        st.markdown("**Activities:**")
                        st.write(f"🎭 Extracurricular: {extracurricular}")
                        st.write(f"🎯 Placement Training: {placement_training}")
                    
                    # Add recommendations based on prediction
                    st.markdown("### 💡 Recommendations")
                    if prediction == "Placed":
                        st.success("🎉 Great job! You're on the right track. Keep maintaining your performance!")
                    else:
                        st.info("""
                        **Focus areas for improvement:**
                        - 📈 Improve CGPA if possible
                        - 💼 Complete more internships
                        - 🛠️ Work on additional projects
                        - 🏆 Attend more workshops/certifications
                        - 🧠 Practice aptitude tests
                        - 🤝 Develop soft skills
                        - 🎭 Participate in extracurricular activities
                        - 🎯 Consider placement training programs
                        """)
                else:
                    st.error("❌ Prediction failed. Please try again.")

# Footer section with tips
st.markdown("---")
st.markdown("## 💡 Tips for Better Placement")

tips_col1, tips_col2, tips_col3 = st.columns(3)

with tips_col1:
    st.markdown("""
    ### 🎓 Academic Excellence
    - Maintain CGPA above 7.5
    - Focus on core subjects
    - Participate in academic competitions
    - Build strong foundation
    """)

with tips_col2:
    st.markdown("""
    ### 💼 Professional Development
    - Complete internships
    - Work on real-world projects
    - Get industry certifications
    - Build a strong portfolio
    """)

with tips_col3:
    st.markdown("""
    ### 🤝 Soft Skills
    - Improve communication
    - Develop leadership skills
    - Practice problem-solving
    - Work on teamwork
    """)

# Prediction history
if st.session_state.predictions_history:
    st.markdown("---")
    st.markdown("## 📈 Prediction History")
    
    history_df = pd.DataFrame(st.session_state.predictions_history)
    history_df['timestamp'] = pd.to_datetime(history_df['timestamp'], unit='s')
    history_df = history_df[['timestamp', 'cgpa', 'status', 'probability']]
    
    st.dataframe(history_df, use_container_width=True)
    
    # Clear history button
    if st.button("🗑️ Clear History"):
        st.session_state.predictions_history = []
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>🎯 <strong>Placement Predictor Pro</strong> - Powered by Machine Learning</p>
    <p>Built with ❤️ using Streamlit, Scikit-learn, and Plotly</p>
</div>
""", unsafe_allow_html=True)
