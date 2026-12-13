
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Retail Sales Prediction",
    page_icon="🛒",
    layout="wide"
)

# -----------------------------
# Load Trained Model
# -----------------------------
MODEL_PATH = "retail_sales_pipeline.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Please check the file location.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()


# -----------------------------
# Get Feature Information
# -----------------------------
try:
    preprocessor = model.named_steps["preprocessor"]

    numerical_pipeline = preprocessor.named_transformers_["num"]
    categorical_pipeline = preprocessor.named_transformers_["cat"]

    numerical_features = list(
        preprocessor.transformers_[0][2]
    )

    categorical_features = list(
        preprocessor.transformers_[1][2]
    )

    numerical_imputer = numerical_pipeline.named_steps["imputer"]
    categorical_encoder = categorical_pipeline.named_steps["encoder"]

    numerical_defaults = dict(
        zip(numerical_features, numerical_imputer.statistics_)
    )

    categorical_options = dict(
        zip(categorical_features, categorical_encoder.categories_)
    )

    feature_order = list(model.feature_names_in_)

except Exception as e:
    st.error(f"Unable to read model feature information: {e}")
    st.stop()


# -----------------------------
# Application Header
# -----------------------------
st.title("🛒 Retail Sales Prediction")

st.write(
    "Predict retail sales using a machine learning model. "
    "Enter the required product and sales details below."
)

st.divider()


# -----------------------------
# Input Form
# -----------------------------
st.subheader("Enter Sales Information")

user_input = {}

with st.form("prediction_form"):

    st.markdown("### Numerical Features")

    numeric_cols = st.columns(2)

    for i, feature in enumerate(numerical_features):

        default_value = numerical_defaults[feature]

        with numeric_cols[i % 2]:
            user_input[feature] = st.number_input(
                label=feature.replace("_", " ").title(),
                value=float(default_value),
                step=1.0
            )

    st.markdown("### Categorical Features")

    categorical_cols = st.columns(2)

    for i, feature in enumerate(categorical_features):

        options = [
            str(value)
            for value in categorical_options[feature]
            if pd.notna(value)
        ]

        with categorical_cols[i % 2]:

            if options:
                user_input[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options
                )
            else:
                user_input[feature] = st.text_input(
                    feature.replace("_", " ").title()
                )

    st.divider()

    predict_button = st.form_submit_button(
        "Predict Sales",
        use_container_width=True
    )


# -----------------------------
# Prediction
# -----------------------------
if predict_button:

    input_df = pd.DataFrame(
        [user_input],
        columns=feature_order
    )

    try:
        prediction = model.predict(input_df)[0]

        st.success("Prediction completed successfully!")

        st.subheader("Predicted Sales Amount")

        st.metric(
            label="Predicted Sales",
            value=f"{prediction:,.2f}"
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "Retail Sales Prediction | Machine Learning Project"
)
