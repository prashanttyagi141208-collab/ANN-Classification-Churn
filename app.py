from pathlib import Path
import pickle

import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "model.h5"
GENDER_ENCODER_PATH = ROOT_DIR / "label_encoder_gender.pkl"
GEOGRAPHY_ENCODER_PATH = ROOT_DIR / "onehot_encoder_geo.pkl"
SCALER_PATH = ROOT_DIR / "scaler.pkl"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")
st.title("Customer Churn Prediction")
st.write("Enter customer details to estimate the likelihood of churn.")

required_files = [
    MODEL_PATH,
    GENDER_ENCODER_PATH,
    GEOGRAPHY_ENCODER_PATH,
    SCALER_PATH,
]
missing_files = [path.name for path in required_files if not path.is_file()]
if missing_files:
    st.error(f"Required model files are missing from {ROOT_DIR}: {', '.join(missing_files)}")
    st.stop()


@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_PATH, compile=False)

    with GENDER_ENCODER_PATH.open("rb") as file:
        gender_encoder = pickle.load(file)

    with GEOGRAPHY_ENCODER_PATH.open("rb") as file:
        geography_encoder = pickle.load(file)

    with SCALER_PATH.open("rb") as file:
        scaler = pickle.load(file)

    return model, gender_encoder, geography_encoder, scaler


model, gender_encoder, geography_encoder, scaler = load_artifacts()
geography_options = [str(value) for value in geography_encoder.categories_[0]]
gender_options = [str(value) for value in gender_encoder.classes_]

with st.form("customer_details"):
    left_column, right_column = st.columns(2)

    with left_column:
        credit_score = st.number_input(
            "Credit score", min_value=300, max_value=850, value=650, step=1
        )
        geography = st.selectbox("Geography", geography_options)
        gender = st.selectbox("Gender", gender_options)
        age = st.number_input("Age", min_value=18, max_value=100, value=40, step=1)
        tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=3, step=1)

    with right_column:
        balance = st.number_input("Account balance", min_value=0.0, value=60000.0, step=1000.0)
        products = st.number_input(
            "Number of products", min_value=1, max_value=4, value=2, step=1
        )
        has_card = st.selectbox("Has a credit card", ["Yes", "No"])
        is_active = st.selectbox("Is an active member", ["Yes", "No"])
        estimated_salary = st.number_input(
            "Estimated salary", min_value=0.0, value=50000.0, step=1000.0
        )

    submitted = st.form_submit_button("Predict churn")

if submitted:
    customer = pd.DataFrame(
        [
            {
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": products,
                "HasCrCard": int(has_card == "Yes"),
                "IsActiveMember": int(is_active == "Yes"),
                "EstimatedSalary": estimated_salary,
            }
        ]
    )
    customer["Gender"] = gender_encoder.transform(customer["Gender"])

    encoded_geography = geography_encoder.transform(customer[["Geography"]])
    geography_features = pd.DataFrame(
        encoded_geography.toarray(),
        columns=geography_encoder.get_feature_names_out(["Geography"]),
    )
    features = pd.concat(
        [customer.drop(columns=["Geography"]), geography_features],
        axis=1,
    )
    features = features.reindex(columns=scaler.feature_names_in_)

    scaled_features = scaler.transform(features)
    churn_probability = float(model.predict(scaled_features, verbose=0)[0, 0])

    st.metric("Churn probability", f"{churn_probability:.1%}")
    if churn_probability >= 0.5:
        st.warning("The model predicts this customer is likely to churn.")
    else:
        st.success("The model predicts this customer is unlikely to churn.")
    st.caption("Prediction threshold: 50%.")
