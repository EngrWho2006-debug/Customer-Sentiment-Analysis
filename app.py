
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os

from datetime import datetime
from src.preprocess import clean_text


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 2. LOAD MACHINE LEARNING MODEL
# ==========================================

MODEL_PATH = "models/sentiment_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"


@st.cache_resource
def load_models():

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


st.title("📊 AI-Based Customer Feedback Sentiment Analysis")

st.markdown(
    "Understand customer opinions using "
    "Artificial Intelligence, NLP and Machine Learning."
)


if not os.path.exists(MODEL_PATH):
    st.error("Sentiment model not found. Train the model first.")
    st.stop()

if not os.path.exists(VECTORIZER_PATH):
    st.error("TF-IDF vectorizer not found. Train the model first.")
    st.stop()


model, vectorizer = load_models()


# ==========================================
# 3. SESSION STATE
# ==========================================

if "review_history" not in st.session_state:
    st.session_state.review_history = []


# ==========================================
# 4. SENTIMENT PREDICTION
# ==========================================

def predict_sentiment(text):

    cleaned_text = clean_text(text)

    if not cleaned_text:
        return None, 0.0

    vectorized_text = vectorizer.transform([cleaned_text])

    prediction = model.predict(vectorized_text)[0]

    probabilities = model.predict_proba(vectorized_text)[0]

    confidence = max(probabilities) * 100

    return prediction, confidence


# ==========================================
# 5. SAVE ANALYSIS
# ==========================================

def save_review(review, sentiment, confidence, source):

    st.session_state.review_history.append({

        "Review": review,
        "Sentiment": sentiment,
        "Confidence": round(confidence, 2),
        "Source": source,
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    })


# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Dashboard",
        "Analyze Review",
        "Bulk Analysis",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.metric(
    "Reviews Analyzed",
    len(st.session_state.review_history)
)


# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Customer Analytics Dashboard")

    history = st.session_state.review_history

    if not history:

        st.info(
            "No reviews analyzed yet. "
            "Go to Analyze Review or Bulk Analysis to begin."
        )

        st.subheader("Available Sentiment Categories")

        col1, col2, col3 = st.columns(3)

        col1.metric("Positive", "😊")
        col2.metric("Negative", "😞")
        col3.metric("Neutral", "😐")

    else:

        df = pd.DataFrame(history)

        total = len(df)

        positive = (df["Sentiment"] == "positive").sum()
        negative = (df["Sentiment"] == "negative").sum()
        neutral = (df["Sentiment"] == "neutral").sum()

        positive_percent = positive / total * 100
        negative_percent = negative / total * 100
        neutral_percent = neutral / total * 100

        # KPI CARDS

        st.subheader("Overall Performance")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", total)

        col2.metric(
            "Positive Reviews",
            positive,
            f"{positive_percent:.1f}%"
        )

        col3.metric(
            "Negative Reviews",
            negative,
            f"{negative_percent:.1f}%"
        )

        col4.metric(
            "Neutral Reviews",
            neutral,
            f"{neutral_percent:.1f}%"
        )

        st.divider()

        # CHART DATA

        chart_data = pd.DataFrame({
            "Sentiment": ["Positive", "Negative", "Neutral"],
            "Count": [positive, negative, neutral]
        })

        # PIE CHART

        st.subheader("Sentiment Distribution")

        fig = px.pie(
            chart_data,
            names="Sentiment",
            values="Count",
            hole=0.5,
            title="Customer Feedback Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # BAR CHART

        st.subheader("Sentiment Comparison")

        bar_fig = px.bar(
            chart_data,
            x="Sentiment",
            y="Count",
            text="Count",
            title="Number of Reviews by Sentiment"
        )

        st.plotly_chart(
            bar_fig,
            use_container_width=True
        )

        # RECENT REVIEWS

        st.subheader("Recent Customer Feedback")

        st.dataframe(
            df.tail(10).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        # DOWNLOAD REPORT

        st.download_button(
            "Download Analytics Report",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="customer_sentiment_report.csv",
            mime="text/csv"
        )


# ==========================================
# 8. SINGLE REVIEW ANALYSIS
# ==========================================

elif page == "Analyze Review":

    st.header("Analyze Customer Feedback")

    review = st.text_area(
        "Enter customer review",
        placeholder="Write your customer feedback here...",
        height=150
    )

    if st.button("Analyze Sentiment", type="primary"):

        if not review.strip():

            st.warning("Please enter a customer review.")

        else:

            sentiment, confidence = predict_sentiment(review)

            if sentiment is None:

                st.warning("Please enter meaningful text.")

            else:

                save_review(
                    review,
                    sentiment,
                    confidence,
                    "Individual"
                )

                st.subheader("Analysis Result")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted Sentiment",
                    sentiment.upper()
                )

                col2.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                if sentiment == "positive":

                    st.success("😊 Positive Customer Feedback")

                elif sentiment == "negative":

                    st.error("😞 Negative Customer Feedback")

                else:

                    st.info("😐 Neutral Customer Feedback")

                st.progress(int(confidence))


# ==========================================
# 9. BULK REVIEW ANALYSIS
# ==========================================

elif page == "Bulk Analysis":

    st.header("Bulk Customer Review Analysis")

    st.write(
        "Upload a CSV file containing a column named 'text'."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            if "text" not in data.columns:

                st.error("CSV must contain a 'text' column.")

            else:

                data = data.dropna(subset=["text"]).copy()

                if data.empty:

                    st.warning("No valid reviews found.")

                else:

                    data["text"] = data["text"].astype(str)

                    results = data["text"].apply(
                        predict_sentiment
                    )

                    data["sentiment"] = results.apply(
                        lambda result: result[0]
                    )

                    data["confidence"] = results.apply(
                        lambda result: round(result[1], 2)
                    )

                    st.success("Bulk analysis completed!")

                    # SAVE REVIEWS

                    for _, row in data.iterrows():

                        if row["sentiment"] is not None:

                            save_review(
                                row["text"],
                                row["sentiment"],
                                row["confidence"],
                                "Bulk CSV"
                            )

                    # METRICS

                    total = len(data)

                    positive = (
                        data["sentiment"] == "positive"
                    ).sum()

                    negative = (
                        data["sentiment"] == "negative"
                    ).sum()

                    neutral = (
                        data["sentiment"] == "neutral"
                    ).sum()

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Total Reviews", total)
                    col2.metric("Positive", positive)
                    col3.metric("Negative", negative)
                    col4.metric("Neutral", neutral)

                    # TABLE

                    st.subheader("Analysis Results")

                    st.dataframe(
                        data,
                        use_container_width=True,
                        hide_index=True
                    )

                    # PIE CHART

                    chart_data = pd.DataFrame({
                        "Sentiment": [
                            "Positive",
                            "Negative",
                            "Neutral"
                        ],
                        "Count": [
                            positive,
                            negative,
                            neutral
                        ]
                    })

                    fig = px.pie(
                        chart_data,
                        names="Sentiment",
                        values="Count",
                        hole=0.4,
                        title="Customer Sentiment Distribution"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    # DOWNLOAD

                    st.download_button(
                        "Download Results",
                        data=data.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="sentiment_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Error processing file: {e}")


# ==========================================
# 10. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.header("About This Project")

    st.write("""
    AI-Based Customer Feedback Sentiment Analysis is a
    Machine Learning application designed to understand
    customer opinions from written feedback.

    **Machine Learning Model:**
    - Logistic Regression

    **Natural Language Processing:**
    - Text Cleaning
    - TF-IDF Vectorization

    **Sentiment Categories:**
    - Positive
    - Negative
    - Neutral

    **Technologies:**
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Plotly
    """)

    st.subheader("Project Objective")

    st.write(
        "Help businesses understand customer satisfaction "
        "and identify negative feedback through automated "
        "sentiment analysis."
    )
