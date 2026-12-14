import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import random


# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# SAMPLE DATA
# =====================================================
np.random.seed(42)

df = pd.DataFrame({"transaction_amount": np.random.randint(20, 1000, 500),
                    "transaction_type": np.random.choice(
                                ["Transfer", "Withdrawal", "Deposit", "Payment"], 500),
                    "channel": np.random.choice(["ATM", "Mobile", "POS", "Online"], 500),
                    "merchant_category": np.random.choice(
                                        ["Retail", "Fuel", "Food", "Electronics"], 500),
                    "prediction": np.random.choice(["Fraud", "Legitimate"], 500, p=[0.7, 0.3])})

# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:

    st.title("🛡️ Fraud Detection")

    selected = option_menu(
        menu_title="Main Menu",
        options=["Dashboard", "Fraud Prediction", "Analytics", "Prediction History","Model Information"],
        icons=["speedometer2", "shield-check", "bar-chart", "clock-history", "cpu"],
        menu_icon="shield-lock",
        default_index=0)

    st.markdown("---")
    st.subheader("Filters")

    transaction_filter = st.multiselect("Transaction Type",
                                    options=df["transaction_type"].unique(),
                                    default=df["transaction_type"].unique())

    channel_filter = st.multiselect("Channel",
                                    options=df["channel"].unique(),
                                    default=df["channel"].unique())

    merchant_filter = st.multiselect("Merchant Category",
                                    options=df["merchant_category"].unique(),
                                    default=df["merchant_category"].unique())

# =====================================================
# FILTER DATA
# =====================================================
filtered_df = df[(df["transaction_type"].isin(transaction_filter)) &
                    (df["channel"].isin(channel_filter)) &
                    (df["merchant_category"].isin(merchant_filter))]

# =====================================================
# DASHBOARD
# =====================================================
if selected == "Dashboard":

    st.title("Fraud Detection Dashboard")
    st.info(
    """
    ### Welcome

    This dashboard provides a real-time overview of financial transactions and
    machine learning fraud predictions.

    Use the navigation menu to explore it features
    """
)
    # st.caption("Machine Learning Powered Fraud Detection System")

    st.divider()

    total_transactions = len(filtered_df)
    fraud_cases = (filtered_df["prediction"] == "Fraud").sum()
    fraud_rate = (fraud_cases / total_transactions) * 100 if total_transactions else 0
    average_amount = filtered_df["transaction_amount"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("💳 Total Transactions", f"{total_transactions:,}","+5.8%")
    col2.metric("🚨 Fraud Cases", f"{fraud_cases:,}", "+10.5%")
    col3.metric("📈 Fraud Rate", f"{fraud_rate:.2f}%", "-5.3%")
    col4.metric("💰 Average Amount", f"${average_amount:.2f}", "+20.6%")

    

    transaction_delta = f"{random.randint(1,10)}%"
    fraud_delta = f"-{random.randint(1,5)}%"
    amount_delta = f"+{random.randint(1,8)}%"

    st.divider()
    left, right = st.columns(2)


    with left:
        st.subheader("🔄 Transaction Type")

        count_transaction = (
            filtered_df["transaction_type"]
            .value_counts()
            .sort_values(ascending=False)
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.pie(
            count_transaction.values,
            labels=count_transaction.index,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white"},
            textprops={"fontsize": 9}
        )

        ax.set_title("Transaction Type Distribution")

        st.pyplot(fig)

    with right:
        st.subheader("📱 Transaction Channels")

        count_channels = (
            filtered_df["channel"]
            .value_counts()
            .sort_values(ascending=False)
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.pie(
            count_channels.values,
            labels=count_channels.index,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white"}
        )

        ax.set_title("Transaction Channel Distribution")

        st.pyplot(fig)

    st.divider()

    st.subheader("Recent Transactions")
    display_df = filtered_df[["transaction_amount", "transaction_type",
        "channel", "merchant_category", "prediction"]]
    
    with st.expander("📋 View Recent Transactions"):

        st.dataframe(display_df.head(15), use_container_width=True,
        hide_index=True)

        st.markdown("---")

    st.caption("Fraud Detection System | Built with Streamlit • Scikit-learn • MySQL")

# =====================================================
# FRAUD PREDICTION
# =====================================================
# ==========================
# FRAUD PREDICTION PAGE
# ==========================

elif selected == "Fraud Prediction":

    st.title("🔍 Fraud Prediction")

    st.caption("Enter the transaction details below to predict whether the transaction is fraudulent.")

    st.divider()

    # -----------------------------
    # Load Model
    # -----------------------------
    @st.cache_resource
    def load_model():
        return joblib.load("model_fraud.joblib")

    model = load_model()

    st.success("✅ Model Loaded")

    # -----------------------------
    # Tabs
    # -----------------------------
    transaction_tab, customer_tab, device_tab = st.tabs(
        [
            "💳 Transaction",
            "👤 Customer",
            "📱 Device & History"
        ]
    )
    st.info(
    """
    Fill in the transaction details above.

    Complete all three sections before clicking **Predict Fraud**.
    """
)
    # ==========================================
# TRANSACTION TAB
# ==========================================

    with transaction_tab:
        with st.expander("💳 Transaction Information", expanded=True):

            st.subheader("💳 Transaction Information")

            left, right = st.columns(2)

            with left:

                transaction_amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help="Enter the amount involved in the transaction."
            )

                transaction_type = st.selectbox(
                "Transaction Type",
                [
                    "Transfer",
                    "Withdrawal",
                    "Deposit",
                    "Payment"
                ],
                help="Select the type of transaction."
            )

            with right:

                merchant_category = st.selectbox(
                "Merchant Category",
                [
                    "Retail",
                    "Fuel",
                    "Food",
                    "Electronics"
                ],
                help="Select the merchant category."
            )

                channel = st.selectbox(
                "Transaction Channel",
                [
                    "ATM",
                    "Mobile",
                    "POS",
                    "Online"
                ],
                help="Select how the transaction was initiated."
            )

    # ==========================================
# CUSTOMER TAB
# ==========================================

    with customer_tab:
        with st.expander("💳 Transaction Information", expanded=True):

            st.subheader("👤 Customer Information")

            left, right = st.columns(2)

            with left:

                account_balance = st.number_input(
                "Account Balance",
                min_value=0.0,
                value=0.0,
                step=100.0,
                help="Current balance in the customer's account."
            )

                customer_segment = st.selectbox(
                "Customer Segment",
                [
                    "Low",
                    "Medium",
                    "High"
                ],
                help="Customer classification."
            )

            with right:

                customer_txn_count = st.number_input(
                "Customer Transaction Count",
                min_value=0,
                value=0,
                step=1,
                help="Total number of transactions previously made by the customer."
            )

                customer_avg_amount = st.number_input(
                "Customer Average Transaction Amount",
                min_value=0.0,
                value=0.0,
                step=10.0,
                help="Average amount spent by the customer."
            )
    # ==========================================

# ==========================================
# DEVICE & HISTORY TAB
# ==========================================

    with device_tab:

        with st.expander("💳 Transaction Information", expanded=True):

            st.subheader("📱 Device & Transaction History")

            left, right = st.columns(2)

            with left:

                device_type = st.selectbox(
                    "Device Type",
                    ["Android", "iOS", "Windows", "Other"],
                    help="Select the device used for the transaction."
                )

                location = st.text_input(
                    "Location",
                    placeholder="e.g. Accra"
                )

                customer_txn_count = st.number_input(
                    "Previous Transaction Count",
                    min_value=0,
                    value=0,
                    step=1,
                    help="Number of transactions the customer made before this transaction."
                )

                days_since_last_visit = st.number_input(
                    "Days Since Last Transaction",
                    min_value=0.0,
                    value=0.0,
                    step=1.0,
                    help="Number of days since the customer's previous transaction."
                )

            with right:

                amount_ratio = st.number_input(
                    "Amount Ratio",
                    min_value=0.0,
                    value=0.0,
                    step=0.01,
                    help="Current transaction amount divided by the customer's previous average transaction amount."
                )

                is_new_max = st.selectbox(
                    "Is This a New Maximum Transaction?",
                    [0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No",
                    help="Does the current transaction exceed the customer's previous highest transaction amount?"
                )

                transaction_date = st.date_input(
                    "Transaction Date"
                )

                st.caption(
                    "First transaction is automatically determined from the previous transaction count."
                )


    # ==========================================
    # PREDICTION BUTTON
    # ==========================================

    st.divider()

    predict = st.button(
        "🚀 Predict Fraud",
        use_container_width=True,
        type="primary"
    )

    if predict:

        if transaction_amount <= 0:

            st.warning("Transaction Amount must be greater than zero.")

        elif location.strip() == "":

            st.warning("Please enter the transaction location.")

        else:

            # Derive calendar features
            txn_day_of_week = transaction_date.weekday()

            is_weekend = int(txn_day_of_week >= 5)

            txn_day_of_month = transaction_date.day

            is_month_end = int(txn_day_of_month >= 28)

            # Determine first transaction
            is_first_txn = int(customer_txn_count == 0)

            # Prepare input data
            input_data = pd.DataFrame({

                "transaction_amount": [transaction_amount],

                "transaction_type": [transaction_type],

                "account_balance": [account_balance],

                "channel": [channel],

                "device_type": [device_type],

                "location": [location],

                "merchant_category": [merchant_category],

                "customer_segment": [customer_segment],

                "customer_txn_count": [customer_txn_count],

                "amount_ratio": [amount_ratio],

                "days_since_last_visit": [days_since_last_visit],

                "is_first_txn": [is_first_txn],

                "txn_day_of_week": [txn_day_of_week],

                "is_weekend": [is_weekend],

                "txn_day_of_month": [txn_day_of_month],

                "is_month_end": [is_month_end],

                "is_new_max": [is_new_max]

            })

            # Make prediction
            prediction = model.predict(input_data)

            st.divider()

            st.subheader("Prediction Result")

            if prediction[0] == 1:

                st.error("🚨 Fraudulent Transaction Detected")

            else:

                st.success("✅ Legitimate Transaction")

            st.subheader("Transaction Summary")

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )
# ANALYTICS
# =====================================================
elif selected == "Analytics":

    st.title("📈 Analytics")
    st.info("Advanced analytics will appear here.")

# =====================================================
# PREDICTION HISTORY
# =====================================================
elif selected == "Prediction History":

    st.title("📜 Prediction History")
    st.info("Prediction history will appear here.")

# =====================================================
# MODEL INFORMATION
# =====================================================
elif selected == "Model Information":

    st.title("🤖 Model Information")

    st.write("### Model")
    st.write("Passive Aggressive Classifier")

    st.write("### This page will contain:")
    st.write("- Confusion Matrix")
    st.write("- Classification Report")
    st.write("- ROC Curve")
    st.write("- ROC-AUC Score")
    st.write("- Precision, Recall and F1-score")
    st.write("- Model Description")