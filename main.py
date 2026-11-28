import streamlit as st

import numpy as np
import joblib
import json
import os
from tensorflow.keras.models import load_model
from PIL import Image

# --- CONFIGURATION ---
MAX_SQFT_LIMIT = 5000  # Isse zyada hone par error aayega

# 1. Page Settings & Custom CSS
st.set_page_config(page_title="Bangalore House Price Predictor", layout="wide")

st.markdown("""
    <style>
    /* Green Button Style */
    div.stButton > button:first-child {
        background-color: #28a745;
        color: white;
        font-size: 20px;
        border-radius: 10px;
        width: 100%;
    }
    div.stButton > button:hover {
        background-color: #218838;
        color: white;
    }
    /* Limitation Box Style */
    .info-box {
        padding: 15px;
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        border-radius: 5px;
        margin-top: 20px;
        color: #856404;
    }
    </style>
    """, unsafe_allow_html=True)


# 2. Load Files
@st.cache_resource
def load_artifacts():
    try:
        model = load_model('BHP_Model.h5')
        scaler = joblib.load('scaler.pkl')
        with open('columns.json', 'r') as f:
            data_columns = json.load(f)['data_columns']
        return model, scaler, data_columns
    except Exception as e:
        return None, None, None


model, scaler, data_columns = load_artifacts()

if model is None:
    st.error("Error: Files missing! Check 'BHP_Model.h5', 'scaler.pkl', 'columns.json'.")
    st.stop()

# --- HEADER (Logo & Title) ---
col1, col2 = st.columns([3, 1])

with col1:
    st.title("🏠 Bangalore House Price Prediction")
    st.write("Calculated via Artificial Neural Network (ANN)")



st.markdown("---")

# --- SIDEBAR (About) ---
# Pehle Photo load karenge
if os.path.exists("profile.jpg"):
    st.sidebar.image("profile.jpg", width=120)  # Emoji ki jagah Photo
    st.sidebar.header("About Developer")    # Text Photo ke neeche
else:
    # Agar photo nahi mili to purana Emoji dikhega
    st.sidebar.header("👨‍💻 About Developer")

# Baaki details
st.sidebar.info("""
* **Name:** Shailesh Dobhal & Prerak khatri
* **Role:** Electrical Engineering Student
* **Email:** shaileshdobhal97@gmail.com  
* **Role number:** 740970105010, 740970105007

This project uses **Deep Learning (ANN)** to predict property rates in Bangalore.
""")


# --- INPUT FORM ---
locations = data_columns[3:]

col_input1, col_input2 = st.columns(2)

with col_input1:
    selected_location = st.selectbox("Select Location", locations, index=None, placeholder="Choose a location...")
    sqft = st.number_input("Total Sqft Area", min_value=100.0, value=None, placeholder="e.g. 1200")

with col_input2:
    bhk = st.number_input("Bedrooms (BHK)", min_value=1.0, value=None, placeholder="e.g. 2")
    bath = st.number_input("Bathrooms", min_value=1.0, value=None, placeholder="e.g. 2")

# --- PREDICT BUTTON LOGIC ---
st.write("")
if st.button("Predict Price 🚀"):

    # Check 1: Empty Fields
    if selected_location is None or sqft is None or bhk is None or bath is None:
        st.warning("⚠️ Please fill ALL details to get a prediction.")

    # Check: Bedroom limit
    elif bhk > 10:
        st.error("❌ Error: Bedrooms cannot be more than 10.")

    # Check: Bathroom limit
    elif bath > 10:
        st.error("❌ Error: Bathrooms cannot be more than 10.")

    # Check: Bathroom vs BHK ratio
    elif bath > bhk + 2:
        st.error("❌ Error: Bathrooms cannot exceed BHK by more than 2.")

    else:
        # Prediction Process
        try:
            x = np.zeros(len(data_columns))
            x[0] = sqft
            x[1] = bath
            x[2] = bhk

            if selected_location in data_columns:
                loc_index = data_columns.index(selected_location)
                x[loc_index] = 1

            x_scaled = scaler.transform([x])
            prediction = model.predict(x_scaled)
            predicted_price = prediction[0][0]

            if predicted_price < 0:
                st.error("⚠️ Error: The input values are confusing the model (Negative Price). Try adjusting Area/BHK.")
            else:
                st.success(f"🏘️ Estimated Price: ₹ {predicted_price:.2f} Lakhs")

        except Exception as e:
            st.error(f"Error: {e}")

# --- BOTTOM DISCLAIMER ---
st.markdown("""
<div class="info-box">
    <b>⚠️ Model Limitations:</b><br>
    This model works best for houses under <b>3 to 4 Crores</b>. 
    It may have higher error for ultra luxury properties due to less data.
    it may have higher error rates for ultra-luxury properties or areas above,5000 sqft.
</div>
""", unsafe_allow_html=True)
