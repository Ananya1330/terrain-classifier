import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Set page configuration
st.set_page_config(
    page_title="Satellite Terrain Classifier",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load model
model = load_model("models/model.h5")

# Class labels with emojis
class_labels = ['Forest', 'River', 'Agriculture', 'Urban']
class_emojis = {'Forest': '🌲', 'River': '💧', 'Agriculture': '🌾', 'Urban': '🏙️'}
class_colors = {
    'Forest': '#22C55E',
    'River': '#3B82F6', 
    'Agriculture': '#F59E0B',
    'Urban': '#8B5CF6'
}

# Enhanced CSS styles for a modern, professional UI
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        /* Global Styles */
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        
        /* Hide Streamlit elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .stDeployButton {display: none;}
        
        /* Custom Header */
        .main-header {
            text-align: center;
            padding: 2rem 0 3rem 0;
            background: linear-gradient(90deg, #06b6d4, #3b82f6, #8b5cf6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        
        .main-title {
            font-size: 3.5rem;
            font-weight: 700;
            margin: 0;
            line-height: 1.1;
            letter-spacing: -0.02em;
        }
        
        .main-subtitle {
            font-size: 1.25rem;
            font-weight: 400;
            margin-top: 0.5rem;
            color: #94a3b8;
            opacity: 0.8;
        }
        
        /* Feature Cards */
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin: 2rem 0;
        }
        
        .feature-card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 1.5rem;
            text-align: center;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }
        
        .feature-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
            border-color: rgba(59, 130, 246, 0.3);
        }
        
        .feature-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, #06b6d4, #3b82f6, #8b5cf6);
            opacity: 0;
            transition: opacity 0.3s ease;
        }
        
        .feature-card:hover::before {
            opacity: 1;
        }
        
        .feature-emoji {
            font-size: 2rem;
            margin-bottom: 0.5rem;
            display: block;
        }
        
        .feature-name {
            font-weight: 600;
            color: #f8fafc;
            margin: 0;
        }
        
        /* Upload Section */
        .upload-container {
            background: rgba(255, 255, 255, 0.03);
            backdrop-filter: blur(10px);
            border: 2px dashed rgba(59, 130, 246, 0.3);
            border-radius: 20px;
            padding: 3rem 2rem;
            text-align: center;
            margin: 2rem 0;
            transition: all 0.3s ease;
        }
        
        .upload-container:hover {
            border-color: rgba(59, 130, 246, 0.6);
            background: rgba(255, 255, 255, 0.05);
        }
        
        /* File uploader styling */
        .stFileUploader > div {
            border: none !important;
            background: transparent !important;
        }
        
        .stFileUploader > div > div {
            background: transparent !important;
            border: none !important;
        }
        
        /* Prediction Results */
        .prediction-container {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(15px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 20px;
            padding: 2rem;
            margin: 2rem 0;
            text-align: center;
        }
        
        .prediction-main {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 1rem;
            color: #f8fafc;
        }
        
        .confidence-score {
            font-size: 1.5rem;
            font-weight: 600;
            color: #06b6d4;
            margin-bottom: 1rem;
        }
        
        .prediction-emoji {
            font-size: 4rem;
            margin-bottom: 1rem;
            display: block;
        }
        
        /* Progress bars for scores */
        .score-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 0.75rem 0;
            padding: 0.5rem 0;
        }
        
        .score-label {
            font-weight: 500;
            color: #f8fafc;
            margin-right: 1rem;
        }
        
        .score-bar {
            flex: 1;
            height: 8px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 4px;
            margin: 0 1rem;
            overflow: hidden;
        }
        
        .score-fill {
            height: 100%;
            border-radius: 4px;
            transition: width 0.8s ease;
        }
        
        .score-value {
            font-weight: 600;
            color: #94a3b8;
            min-width: 60px;
            text-align: right;
        }
        
        /* Image display */
        .uploaded-image {
            border-radius: 16px;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
            margin: 2rem 0;
        }
        
        /* Footer */
        .custom-footer {
            text-align: center;
            padding: 3rem 0 2rem 0;
            margin-top: 4rem;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            color: #64748b;
        }
        
        .footer-links {
            display: flex;
            justify-content: center;
            gap: 2rem;
            margin-top: 1rem;
        }
        
        .footer-link {
            color: #3b82f6;
            text-decoration: none;
            font-weight: 500;
            transition: color 0.3s ease;
        }
        
        .footer-link:hover {
            color: #06b6d4;
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .main-title {
                font-size: 2.5rem;
            }
            
            .feature-grid {
                grid-template-columns: repeat(2, 1fr);
            }
            
            .upload-container {
                padding: 2rem 1rem;
            }
        }
        
        /* Custom button styling */
        .stButton > button {
            background: linear-gradient(135deg, #3b82f6, #1d4ed8);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(59, 130, 246, 0.4);
            background: linear-gradient(135deg, #1d4ed8, #1e40af);
        }
        
        /* Expander styling */
        .streamlit-expanderHeader {
            background: rgba(255, 255, 255, 0.05) !important;
            border-radius: 12px !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
        }
        
        .streamlit-expanderContent {
            background: rgba(255, 255, 255, 0.02) !important;
            border-radius: 0 0 12px 12px !important;
        }
    </style>
""", unsafe_allow_html=True)

# Custom header
st.markdown("""
    <div class="main-header">
        <h1 class="main-title">🛰️ Terrain Classifier</h1>
        <p class="main-subtitle">AI-powered satellite image analysis</p>
    </div>
""", unsafe_allow_html=True)

# Feature cards
st.markdown("""
    <div class="feature-grid">
        <div class="feature-card">
            <span class="feature-emoji">🌲</span>
            <h3 class="feature-name">Forest</h3>
        </div>
        <div class="feature-card">
            <span class="feature-emoji">💧</span>
            <h3 class="feature-name">River</h3>
        </div>
        <div class="feature-card">
            <span class="feature-emoji">🌾</span>
            <h3 class="feature-name">Agriculture</h3>
        </div>
        <div class="feature-card">
            <span class="feature-emoji">🏙️</span>
            <h3 class="feature-name">Urban</h3>
        </div>
    </div>
""", unsafe_allow_html=True)

# Upload section with custom styling
st.markdown('<div class="upload-container">', unsafe_allow_html=True)
st.markdown("### 📤 Upload Satellite Image")
st.markdown("*Supports JPEG and PNG formats*")
uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None:
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Display uploaded image with custom styling
        st.markdown("### 🖼️ Uploaded Image")
        st.image(uploaded_file, use_column_width=True, caption="")
    
    with col2:
        # Preprocess image
        img = Image.open(uploaded_file).resize((64, 64))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # Predict
        with st.spinner('🤖 Analyzing image...'):
            prediction = model.predict(img_array)
            predicted_class = class_labels[np.argmax(prediction)]
            confidence = float(np.max(prediction)) * 100
        
        # Display prediction results
        st.markdown(f"""
            <div class="prediction-container">
                <span class="prediction-emoji">{class_emojis[predicted_class]}</span>
                <div class="prediction-main">{predicted_class}</div>
                <div class="confidence-score">{confidence:.1f}% confidence</div>
            </div>
        """, unsafe_allow_html=True)
    
    # Detailed scores section
    st.markdown("### 📊 Detailed Analysis")
    
    # Create progress bars for all predictions
    scores_html = ""
    for i, (label, score) in enumerate(zip(class_labels, prediction[0])):
        percentage = score * 100
        color = class_colors[label]
        
        scores_html += f"""
            <div class="score-item">
                <span class="score-label">{class_emojis[label]} {label}</span>
                <div class="score-bar">
                    <div class="score-fill" style="width: {percentage}%; background: {color};"></div>
                </div>
                <span class="score-value">{percentage:.1f}%</span>
            </div>
        """
    
    st.markdown(f'<div style="background: rgba(255, 255, 255, 0.05); border-radius: 16px; padding: 1.5rem; margin: 1rem 0;">{scores_html}</div>', unsafe_allow_html=True)

# Custom footer
st.markdown("""
    <div class="custom-footer">
        <p>🚀 <strong>Powered by Advanced Machine Learning</strong></p>
        <p>Built with TensorFlow • Streamlit • Computer Vision</p>
        <div class="footer-links">
            <a href="#" class="footer-link">Documentation</a>
            <a href="#" class="footer-link">API Reference</a>
            <a href="#" class="footer-link">GitHub</a>
        </div>
    </div>
""", unsafe_allow_html=True)