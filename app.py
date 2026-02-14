import streamlit as st
import pickle
import re
import string

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 AI Fake News Detection System")
st.write("Paste a news article below to check whether it is REAL or FAKE.")

# -----------------------------
# LOAD MODEL
# -----------------------------
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -----------------------------
# TEXT CLEANING FUNCTION
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

# -----------------------------
# USER INPUT
# -----------------------------
news_input = st.text_area(
    "Enter News Text:",
    height=200
)

# -----------------------------
# PREDICTION BUTTON
# -----------------------------
if st.button("Predict"):

    if news_input.strip() == "":
        st.warning("Please enter some news text.")
    else:
        cleaned = clean_text(news_input)
        vectorized = vectorizer.transform([cleaned])

        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        confidence = max(probabilities) * 100

        if prediction == 1:
            st.success("✅ This looks like REAL news.")
        else:
            st.error("❌ This looks like FAKE news.")

        st.info(f"Confidence Score: {confidence:.2f}%")