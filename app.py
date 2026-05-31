import streamlit as st
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

st.title("Sentiment Analysis App")

review = st.text_area("Enter your review")

if st.button("Analyze"):
    if review.strip():
        result = classifier(review)
        st.write("Sentiment:", result[0]["label"])
        st.write("Confidence:", round(result[0]["score"] * 100, 2), "%")
    else:
        st.warning("Please enter a review")