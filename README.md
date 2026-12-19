<<<<<<< HEAD

# AI-Based Customer Feedback Sentiment Analysis

## Overview

An AI-powered application that analyzes customer feedback
using Natural Language Processing and Machine Learning.

The system classifies customer reviews into:

- Positive
- Negative
- Neutral

## Features

- Customer review sentiment prediction
- Text preprocessing
- TF-IDF feature extraction
- Logistic Regression classification
- Bulk CSV review analysis
- Sentiment distribution visualization
- Downloadable analysis reports

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLP
- TF-IDF
- Logistic Regression
- Streamlit
- Plotly

## Project Structure

```text
Customer-Sentiment-Analysis/
├── dataset/
│   └── reviews.csv
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
├── src/
│   ├── preprocess.py
│   └── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python -m src.train_model
```

## Run the Application

```bash
streamlit run app.py
```

## Model

TF-IDF + Logistic Regression

## Sentiment Classes

- Positive
- Negative
- Neutral

## Future Improvements

- BERT-based sentiment analysis
- Aspect-based sentiment analysis
- Multilingual customer feedback
- Real-time analytics
- Customer satisfaction prediction

## Author

Pragya Singh
=======
# Customer-Sentiment-Analysis
AI-Based Customer Feedback Sentiment Analysis using Python, NLP, TF-IDF, Logistic Regression and Streamlit.
>>>>>>> 6ab9655471b2941cf1de67444a096404bb829de0
