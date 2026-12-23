import streamlit as st
import pandas as pd
import joblib

# Configure the web application
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load the trained model and feature names
@st.cache_resource
def load_model():
    model = joblib.load("fraud_detection_model.pkl")
    features = joblib.load("feature_names.pkl")
    return model, features


model, feature_names = load_model()

# Application title
st.title("💳 Credit Card Fraud Detection System")

st.subheader("Machine Learning Based Fraud Detection")

st.write(
    "This application uses a trained Random Forest "
    "machine learning model to identify potentially "
    "fraudulent credit card transactions."
)

st.success("Machine Learning Model Loaded Successfully!")

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Page",
    ["Home", "Fraud Prediction", "Model Performance"]
)

# Home page
if page == "Home":

    st.header("Project Overview")

    st.write(
        "The objective of this project is to detect "
        "fraudulent credit card transactions using "
        "machine learning algorithms."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", "284,807")
    col2.metric("Genuine Transactions", "284,315")
    col3.metric("Fraudulent Transactions", "492")

    st.divider()

    st.header("Random Forest Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "99.95%")
    col2.metric("Precision", "90.59%")
    col3.metric("Recall", "78.57%")
    col4.metric("F1-Score", "84.15%")

    st.divider()

    st.subheader("Transaction Distribution")

    st.image("transaction_distribution.png")

# Fraud prediction page

elif page == "Fraud Prediction":

    st.header("Fraud Prediction")

    st.write(
        "Select a sample credit card transaction "
        "and use the trained machine learning model "
        "to predict whether it is genuine or fraudulent."
    )

    # Load transaction dataset
    data = pd.read_csv("sample_transactions.csv")

    # Select transaction type
    transaction_type = st.selectbox(
        "Select Transaction Type",
        ["Genuine Transaction", "Fraudulent Transaction"]
    )

    # Filter transactions
    if transaction_type == "Genuine Transaction":
        samples = data[data["Class"] == 0]
    else:
        samples = data[data["Class"] == 1]

    # Select a sample transaction
    sample_number = st.number_input(
        "Select Sample Number",
        min_value=1,
        max_value=len(samples),
        value=1,
        step=1
    )

    sample = samples.iloc[[int(sample_number) - 1]]

    # Prepare transaction features
    transaction = sample[list(feature_names)]

    st.subheader("Transaction Details")

    col1, col2 = st.columns(2)

    col1.metric(
        "Transaction Amount",
        f"{sample['Amount'].iloc[0]:.2f}"
    )

    col2.metric(
        "Transaction Time",
        f"{sample['Time'].iloc[0]:.2f} seconds"
    )

    with st.expander("View All Transaction Features"):
        st.dataframe(transaction.T)

    st.divider()

    # Predict transaction
    if st.button("Predict Transaction", type="primary"):

        prediction = model.predict(transaction)[0]

        fraud_index = list(model.classes_).index(1)

        fraud_probability = model.predict_proba(
            transaction
        )[0][fraud_index]

        st.subheader("Prediction Result")

        if prediction == 0:
            st.success("Genuine Transaction Detected")
        else:
            st.error("Fraudulent Transaction Detected!")

        st.metric(
            "Estimated Fraud Probability",
            f"{fraud_probability * 100:.2f}%"
        )

        st.progress(float(fraud_probability))

        actual_class = sample["Class"].iloc[0]

        if actual_class == 0:
            st.write("Actual Class: Genuine Transaction")
        else:
            st.write("Actual Class: Fraudulent Transaction")

        if prediction == actual_class:
            st.success("Prediction matches the actual class.")
        else:
            st.warning("Prediction does not match the actual class.")

    st.caption(
        "Educational demonstration using existing dataset samples."
    )


# Model performance page
elif page == "Model Performance":

    st.header("Model Performance Comparison")

    st.image("model_comparison.png")

    st.subheader("Logistic Regression Confusion Matrix")

    st.image("confusion_matrix.png")

    st.subheader("Random Forest Confusion Matrix")

    st.image("random_forest_confusion_matrix.png")

# Footer
st.divider()

st.caption(
    "Credit Card Fraud Detection | "
    "Machine Learning Project | Python & Streamlit"
)