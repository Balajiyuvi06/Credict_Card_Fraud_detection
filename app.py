import streamlit as st
import pandas as pd
import pickle

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------------------
# Custom CSS for a clean, professional look
# ---------------------------
st.markdown("""
    <style>
        .main {
            padding-top: 1rem;
        }
        .block-container {
            max-width: 780px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1 {
            font-weight: 700;
            font-size: 2rem !important;
            color: #1a1a2e;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            color: #6b7280;
            font-size: 0.95rem;
            margin-bottom: 2rem;
        }
        .section-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #374151;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-top: 1.5rem;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid #e5e7eb;
            padding-bottom: 0.4rem;
        }
        div[data-testid="stButton"] button {
            background-color: #1a1a2e;
            color: white;
            border-radius: 8px;
            padding: 0.6rem 2rem;
            font-weight: 600;
            border: none;
            width: 100%;
            margin-top: 1rem;
        }
        div[data-testid="stButton"] button:hover {
            background-color: #0f0f1e;
            color: white;
        }
        .result-card {
            padding: 1.2rem 1.5rem;
            border-radius: 10px;
            margin-top: 1.5rem;
            font-size: 1.05rem;
            font-weight: 600;
        }
        .result-fraud {
            background-color: #fef2f2;
            border: 1px solid #fca5a5;
            color: #b91c1c;
        }
        .result-safe {
            background-color: #f0fdf4;
            border: 1px solid #86efac;
            color: #15803d;
        }
        .prob-text {
            font-weight: 400;
            font-size: 0.9rem;
            color: #6b7280;
            margin-top: 0.3rem;
        }
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ---------------------------
# Load trained model
# ---------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ---------------------------
# Header
# ---------------------------
st.markdown("# 💳 Credit Card Fraud Detection")
st.markdown('<p class="subtitle">Enter transaction details below to assess fraud risk in real time.</p>', unsafe_allow_html=True)

# ---------------------------
# Input form
# ---------------------------
with st.form("fraud_form"):

    st.markdown('<div class="section-label">Transaction Details</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        transaction_id = st.number_input("Transaction ID", min_value=1, value=1)
        amount = st.number_input("Amount (₹)", min_value=0.0, value=100.0, step=10.0)
    with col2:
        transaction_hour = st.slider("Transaction Hour", 0, 23, 12)
        merchant_category = st.selectbox(
            "Merchant Category",
            ["Clothing", "Electronics", "Food", "Grocery", "Travel"]
        )

    st.markdown('<div class="section-label">Risk Indicators</div>', unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        foreign_transaction = st.selectbox("Foreign Transaction?", ["No", "Yes"])
        location_mismatch = st.selectbox("Location Mismatch?", ["No", "Yes"])
    with col4:
        device_trust_score = st.slider("Device Trust Score", 0, 100, 70)
        velocity_last_24h = st.number_input("Transactions in Last 24h", min_value=0, value=1)

    st.markdown('<div class="section-label">Cardholder Info</div>', unsafe_allow_html=True)
    cardholder_age = st.slider("Cardholder Age", 18, 100, 35)

    submitted = st.form_submit_button("Analyze Transaction")

# ---------------------------
# Feature preparation
# ---------------------------
feature_columns = [
    'transaction_id', 'amount', 'transaction_hour', 'foreign_transaction',
    'location_mismatch', 'device_trust_score', 'velocity_last_24h',
    'cardholder_age', 'merchant_category_Electronics',
    'merchant_category_Food', 'merchant_category_Grocery',
    'merchant_category_Travel'
]

if submitted:
    input_dict = {
        'transaction_id': transaction_id,
        'amount': amount,
        'transaction_hour': transaction_hour,
        'foreign_transaction': 1 if foreign_transaction == "Yes" else 0,
        'location_mismatch': 1 if location_mismatch == "Yes" else 0,
        'device_trust_score': device_trust_score,
        'velocity_last_24h': velocity_last_24h,
        'cardholder_age': cardholder_age,
        'merchant_category_Electronics': 1 if merchant_category == "Electronics" else 0,
        'merchant_category_Food': 1 if merchant_category == "Food" else 0,
        'merchant_category_Grocery': 1 if merchant_category == "Grocery" else 0,
        'merchant_category_Travel': 1 if merchant_category == "Travel" else 0,
    }
    input_df = pd.DataFrame([input_dict], columns=feature_columns)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.markdown(f"""
            <div class="result-card result-fraud">
                ⚠️ Fraudulent Transaction Detected
                <div class="prob-text">Fraud probability: {probability:.2%}</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="result-card result-safe">
                ✅ Transaction Looks Legitimate
                <div class="prob-text">Fraud probability: {probability:.2%}</div>
            </div>
        """, unsafe_allow_html=True)

    with st.expander("View input summary"):
        st.dataframe(input_df, use_container_width=True)
