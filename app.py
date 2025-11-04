import streamlit as st
from transformers import pipeline

# Page setup
st.set_page_config(page_title="🧠 AI Personality Analyzer", page_icon="🧠", layout="centered")

# Title and description
st.title("🧠 AI Personality Analyzer")
st.write("Analyze your personality and emotional tone based on your writing. Powered by Hugging Face Transformers.")

# Input text
user_text = st.text_area("✍️ Write something about yourself, your thoughts, or how you feel today:")

# Load sentiment analysis model
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

model = load_model()

# Analyze button
if st.button("🔍 Analyze Personality"):
    if user_text.strip():
        with st.spinner("Analyzing your text... please wait ⏳"):
            results = model(user_text)

        label = results[0]['label']
        score = results[0]['score']

        # Basic interpretation
        if label == "POSITIVE":
            personality = "You seem optimistic, confident, and emotionally balanced. 🌞"
        elif label == "NEGATIVE":
            personality = "You appear thoughtful, introspective, or currently under emotional stress. 🌧️"
        else:
            personality = "You seem calm, analytical, or neutral in expressing emotions. 🌿"

        # Output
        st.subheader("🧩 Personality Summary")
        st.write(f"**Mood Detected:** {label}")
        st.write(f"**Confidence Score:** {score:.2f}")
        st.success(personality)
    else:
        st.warning("Please write something before analyzing.")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using Streamlit and Hugging Face Transformers.")
