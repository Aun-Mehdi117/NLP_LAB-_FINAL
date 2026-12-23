import os

import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Airline Tweet Sentiment", page_icon="✈️", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "model", "best_model.pkl"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl"))
    return model, vectorizer


model, vectorizer = load_artifacts()

EXAMPLES = {
    "Negative": "@united my flight was cancelled and nobody will help me",
    "Neutral": "@JetBlue what time does check-in open for flight 122?",
    "Positive": "@SouthwestAir thank you, the crew was amazing!",
}

if "text_input" not in st.session_state:
    st.session_state["text_input"] = ""


def set_example(text):
    st.session_state["text_input"] = text


# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write(
        "This app classifies a tweet about a US airline as negative, "
        "neutral or positive using a TF-IDF text representation and a machine "
        "learning classifier trained on the Twitter US Airline Sentiment dataset."
    )
    st.subheader("Sentiments")
    for c in model.classes_:
        st.write(f"- {c}")
    st.subheader("Try an example")
    for label, text in EXAMPLES.items():
        st.button(label, on_click=set_example, args=(text,), use_container_width=True)

# ---------- Main page ----------
st.title("✈️ Airline Tweet Sentiment Classifier")
st.write("Paste a tweet about an airline and the model will predict its sentiment.")

user_text = st.text_area(
    "Tweet text",
    key="text_input",
    height=160,
    placeholder="e.g. @united my bag never arrived...",
)

if st.button("Predict sentiment", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned.strip():
            st.warning(
                "After cleaning, no usable words were left. "
                "Please enter a longer, more descriptive text."
            )
        else:
            features = vectorizer.transform([cleaned])
            predicted = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]

            prob_df = (
                pd.DataFrame({"Sentiment": model.classes_, "Confidence": probabilities})
                .sort_values("Confidence", ascending=False)
                .reset_index(drop=True)
            )
            top_conf = prob_df.loc[0, "Confidence"]

            st.success(f"Predicted sentiment: **{predicted}**")
            st.metric("Confidence", f"{top_conf * 100:.1f}%")
            if top_conf < 0.6:
                st.info("The model is not very confident about this prediction.")

            st.subheader("Confidence for each sentiment")
            st.bar_chart(prob_df.set_index("Sentiment")["Confidence"])

            display_df = prob_df.copy()
            display_df["Confidence"] = (display_df["Confidence"] * 100).round(2).astype(str) + "%"
            st.dataframe(display_df, hide_index=True, use_container_width=True)

            with st.expander("See the cleaned text the model used"):
                st.code(cleaned)
