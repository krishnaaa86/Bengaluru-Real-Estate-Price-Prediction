import streamlit as st
import pickle
import json
import numpy as np

# 1. Page Configuration & Header Setup
st.set_page_config(
    page_title="Real Estate Price Predictor",
    page_icon="🏡",
    layout="centered"
)

st.title("🏡 Bengaluru Real Estate Price Prediction")
st.markdown("---")
st.write("Provide the structural specifications below to estimate the current market valuation of the property.")

# 2. Optimized Pipeline Resource Loading
@st.cache_resource
def load_model_artifacts():
    """Loads the serialized regression model and feature column blueprint."""
    # Load the trained linear regression model architecture
    with open("bangalore_home_prices_model.pickle", "rb") as f:
        model = pickle.load(f)
        
    # Load the corresponding categorical and numerical column schema
    with open("columns.json", "r") as f:
        data_columns = json.load(f)['data_columns']
        
    return model, data_columns

try:
    model, data_columns = load_model_artifacts()
    # Categorical slicing: First 3 columns are numerical (sqft, bath, bhk), rest are structural locations
    locations = data_columns[3:]
except Exception as e:
    st.error(f"Execution Error: Failed to safely resolve backend serialization artifacts. Details: {e}")
    st.stop()

# 3. User Interface (UI) Parameter Controls
st.subheader("Property Specifications")

# Numerical input control for property square footage
sqft = st.number_input(
    "Total Area (Square Feet)", 
    min_value=300, 
    max_value=50000, 
    value=1000, 
    step=50
)

# Multi-column grid configuration for discrete input elements
col1, col2 = st.columns(2)
with col1:
    bhk = st.selectbox("BHK Configuration (Bedrooms)", [1, 2, 3, 4, 5, 6, 7, 8], index=1)
with col2:
    bath = st.selectbox("Bathroom Count", [1, 2, 3, 4, 5, 6, 7, 8], index=1)

# Categorical input dropdown mapped directly from the serialized configuration matrix
location = st.selectbox("Target Regional Location", [loc.upper() for loc in locations])

st.markdown("<br>", unsafe_allow_html=True)

# 4. Production Inference Engine
if st.button("Predict Valuation 💰", type="primary"):
    # Locate the target feature column mapping inside the blueprint index
    loc_index = -1
    if location.lower() in data_columns:
        loc_index = data_columns.index(location.lower())
    
    # Initialize an input feature vector structural layout matching the training domain
    x = np.zeros(len(data_columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    
    # Apply Hot-Encoding dynamically to flag the designated geographical matrix location
    if loc_index >= 0:
        x[loc_index] = 1
    
    # Forward the constructed vector to the runtime linear regression predictor
    predicted_price = model.predict([x])[0]
    
    # Render final output projection inside an intuitive UI visual container
    st.markdown("---")
    if predicted_price < 0:
        st.warning("⚠️ The input parameter variance is outside the model's standard range to produce a reliable positive valuation. Please check the structural parameters entered.")
    else:
        st.success(f"### Estimated Property Price: ₹ {predicted_price:.2f} Lakhs")