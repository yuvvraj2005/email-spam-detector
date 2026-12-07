import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from predict import predict_email

st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="wide"
)

MODEL_PATH = Path("models/spam_classifier.joblib")
METRICS_PATH = Path("reports/metrics.json")
CONFUSION_PATH = Path("reports/confusion_matrix.png")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("📧 Email Spam Detector")
st.caption("Machine Learning powered email classification system")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train.py` first.")
    st.stop()

model = load_model()

tab1, tab2, tab3 = st.tabs([
    "🔍 Detect Spam",
    "📊 Model Performance",
    "ℹ️ About"
])

with tab1:
    st.subheader("Analyze an email")

    email_text = st.text_area(
        "Paste your email content below",
        height=230,
        placeholder="Subject: Congratulations! You won a prize..."
    )

    if st.button("Analyze Email", type="primary"):
        if not email_text.strip():
            st.warning("Please enter an email first.")
        else:
            result = predict_email(email_text, model)

            st.session_state.setdefault("history", [])
            st.session_state.history.insert(0, {
                "Prediction": result["label"].upper(),
                "Confidence": f'{result["confidence"]:.2f}%',
                "Preview": email_text[:90].replace("\n", " ")
            })
            st.session_state.history = st.session_state.history[:10]

            if result["label"] == "spam":
                st.error("🚨 This email is classified as SPAM.")
            else:
                st.success("✅ This email is classified as HAM (legitimate).")

            col1, col2 = st.columns(2)

            col1.metric("Prediction", result["label"].upper())
            col2.metric("Confidence", f'{result["confidence"]:.2f}%')

            st.write("### Class probabilities")
            st.progress(
                result["probabilities"].get("spam", 0) / 100,
                text=f'Spam: {result["probabilities"].get("spam", 0):.2f}%'
            )
            st.progress(
                result["probabilities"].get("ham", 0) / 100,
                text=f'Ham: {result["probabilities"].get("ham", 0):.2f}%'
            )

            st.caption(
                "Confidence is the model's estimated class probability, "
                "not a guarantee that the classification is correct."
            )

    if st.session_state.get("history"):
        st.divider()
        st.subheader("Recent predictions")
        st.dataframe(
            pd.DataFrame(st.session_state.history),
            use_container_width=True,
            hide_index=True
        )

with tab2:
    st.subheader("Model evaluation")

    if METRICS_PATH.exists():
        with METRICS_PATH.open() as f:
            metrics = json.load(f)

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f'{metrics["accuracy"] * 100:.2f}%')
        col2.metric("Training emails", metrics["training_samples"])
        col3.metric("Testing emails", metrics["testing_samples"])

        st.write("### Class distribution")
        st.bar_chart(
            pd.Series(metrics["class_distribution"], name="Emails")
        )

        st.write("### Classification report")
        report = metrics["classification_report"]
        report_df = pd.DataFrame(report).T
        st.dataframe(report_df.round(3), use_container_width=True)

    if CONFUSION_PATH.exists():
        st.write("### Confusion matrix")
        st.image(str(CONFUSION_PATH), use_container_width=True)
    else:
        st.info("Train the model to generate evaluation reports.")

with tab3:
    st.subheader("About this project")
    st.write("""
    This application uses Natural Language Processing (NLP) and
    Machine Learning to classify email messages.

    **Technologies**
    - Python
    - Scikit-learn
    - TF-IDF Vectorization
    - Multinomial Naive Bayes
    - Streamlit
    - Pandas and Matplotlib

    **Dataset:** Apache SpamAssassin Public Corpus.

    **Disclaimer:** This is an educational email-content classifier.
    It does not inspect attachments, verify sender identity, or guarantee
    protection against phishing and malicious emails.
    """)
