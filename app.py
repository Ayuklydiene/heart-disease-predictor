import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Heart Disease Risk Prediction System",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "heart_disease_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")
METADATA_PATH = os.path.join(BASE_DIR, "model", "metadata.json")
DATA_PATH = os.path.join(BASE_DIR, "data", "hospital_heart_disease.csv")

st.title("Heart Disease Risk Prediction System")
st.caption("Hospital Patient Risk Assessment")

st.info("For the main web application interface, please run server.py (http://localhost:8000)")
