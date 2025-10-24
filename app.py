import streamlit as st
import pandas as pd
from src.preprocess import preprocess
from src.clustering import run_dbscan
from src.evaluator import evaluate

st.set_page_config(page_title="DBSCAN Intrusion Detection", layout="wide")
st.title("🔍 DBSCAN Intrusion Detection System")

st.markdown("""
Upload your **Train_data.csv** or **Test_data.csv**  
and run DBSCAN to detect anomalies (intrusions).
""")

uploaded_file = st.file_uploader("📂 Upload CSV File", type=["csv"])

# Sidebar for DBSCAN params
st.sidebar.header("⚙️ DBSCAN Parameters")
eps = st.sidebar.slider("eps (neighborhood radius)", 0.1, 5.0, 0.5, 0.1)
min_samples = st.sidebar.slider("min_samples", 1, 20, 5, 1)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.write(df.head())

    # Preprocess
    X, y, df_processed = preprocess(df)

    # Run DBSCAN
    st.subheader("🚀 Running DBSCAN...")
    labels = run_dbscan(X, eps=eps, min_samples=min_samples)
    df_processed['cluster'] = labels
    st.write(df_processed.head())

    # Evaluation
    st.subheader("📈 Evaluation")
    report_df = evaluate(labels, y)
    st.dataframe(report_df)

    # Cluster distribution
    st.subheader("📊 Cluster Distribution")
    st.bar_chart(df_processed['cluster'].value_counts())

    # Download clustered dataset
    st.subheader("💾 Download Results")
    csv_out = df_processed.to_csv(index=False).encode('utf-8')
    st.download_button(
        "Download CSV with Cluster Labels",
        data=csv_out,
        file_name="clustered_results.csv",
        mime="text/csv"
    )
else:
    st.info("Please upload a CSV file to begin.")
