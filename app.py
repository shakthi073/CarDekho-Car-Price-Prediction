"""Streamlit application for estimating Indian used-car selling prices."""
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl"

EXPECTED_COLUMNS = [
    "vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats",
    "seller_type_Dealer", "seller_type_Individual", "seller_type_Trustmark Dealer",
    "fuel_type_CNG", "fuel_type_Diesel", "fuel_type_Electric",
    "fuel_type_LPG", "fuel_type_Petrol",
    "transmission_type_Automatic", "transmission_type_Manual",
]

NUMERIC_FIELDS = {
    "vehicle_age": (0, 50),
    "km_driven": (0, 2_000_000),
    "mileage": (0, 100),
    "engine": (0, 10_000),
    "max_power": (0, 2_000),
    "seats": (1, 20),
}
ALLOWED = {
    "seller_type": {"Dealer", "Individual", "Trustmark Dealer"},
    "fuel_type": {"CNG", "Diesel", "Electric", "LPG", "Petrol"},
    "transmission_type": {"Automatic", "Manual"},
}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run 'python train_model.py' before starting the app."
        )
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


st.set_page_config(
    page_title="CarDekho Used Car Price Estimator",
    page_icon="🚗",
    layout="wide",
)

st.title("Used Car Price Estimator")
st.write("Enter the vehicle specifications to estimate its selling price.")

vehicle_age = st.number_input("Vehicle age (years)", min_value=0.0, max_value=50.0, value=5.0, step=1.0)
km_driven = st.number_input("Kilometres driven (km)", min_value=0.0, max_value=2_000_000.0, value=50_000.0, step=1_000.0)
mileage = st.number_input("Mileage (km/l)", min_value=0.0, max_value=100.0, value=18.0, step=0.1)
engine = st.number_input("Engine capacity (cc)", min_value=0.0, max_value=10_000.0, value=1_200.0, step=50.0)
max_power = st.number_input("Maximum power (bhp)", min_value=0.0, max_value=2_000.0, value=80.0, step=1.0)
seats = st.number_input("Number of seats", min_value=1, max_value=20, value=5, step=1)
seller_type = st.selectbox("Seller type", ["Dealer", "Individual", "Trustmark Dealer"])
fuel_type = st.selectbox("Fuel type", ["CNG", "Diesel", "Electric", "LPG", "Petrol"])
transmission_type = st.selectbox("Transmission", ["Automatic", "Manual"])

numeric_values = {
    "vehicle_age": vehicle_age,
    "km_driven": km_driven,
    "mileage": mileage,
    "engine": engine,
    "max_power": max_power,
    "seats": float(seats),
}

if st.button("Predict selling price", type="primary", use_container_width=True):
    try:
        row = {column: 0 for column in EXPECTED_COLUMNS}
        for field, (minimum, maximum) in NUMERIC_FIELDS.items():
            value = float(numeric_values[field])
            if not np.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f"{field.replace('_', ' ').title()} must be between {minimum} and {maximum}.")
            row[field] = int(value) if field == "seats" else value

        selections = {
            "seller_type": seller_type,
            "fuel_type": fuel_type,
            "transmission_type": transmission_type,
        }
        for field, value in selections.items():
            if value not in ALLOWED[field]:
                raise ValueError(f"Invalid {field.replace('_', ' ')} selection.")
            encoded_column = f"{field}_{value}"
            if encoded_column not in row:
                raise ValueError(f"Unsupported {field} value.")
            row[encoded_column] = 1

        input_df = pd.DataFrame([row], columns=EXPECTED_COLUMNS)
        model = load_model()
        prediction = float(model.predict(input_df)[0])
        if not np.isfinite(prediction):
            raise ValueError("The model returned an invalid prediction.")

        st.success(f"Estimated selling price: ₹{prediction:,.0f}")
    except FileNotFoundError as exc:
        st.error(str(exc))
    except (TypeError, ValueError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
