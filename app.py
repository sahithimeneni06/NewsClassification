import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="News Headline Classifier",
    page_icon="📰",
    layout="centered",
)

st.markdown("""
    <style>
         body {
            background: radial-gradient(circle at 30% 30%, 
                rgba(215, 235, 245, 0.9) 0%, 
                rgba(230, 245, 255, 0.9) 40%, 
                rgba(200, 225, 240, 0.9) 70%, 
                rgba(245, 250, 255, 0.95) 100%);
            background-attachment: fixed;
            background-size: cover;
        }

    .stApp {
            background: radial-gradient(circle at 30% 30%, 
                rgba(215, 235, 245, 0.9) 0%, 
                rgba(230, 245, 255, 0.9) 40%, 
                rgba(200, 225, 240, 0.9) 70%, 
                rgba(245, 250, 255, 0.95) 100%);
            background-attachment: fixed;
            background-size: cover;
        }

        /* Optional: Beautiful Glass Block for Components */
        .main-block {
            background: rgba(255, 255, 255, 0.55);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            padding: 25px;
            border-radius: 18px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        }
        .main-title {
            font-size: 42px;
            font-weight: 800;
            text-align: center;
            background: linear-gradient(90deg, #007bff, #9c27b0, #ff1493);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 10px;
        }
        .subtitle {
            font-size: 18px;
            text-align: center;
            color: #666;
            margin-bottom: 35px;
        }
        .card {
            padding: 25px;
            border-radius: 18px;
            margin-top: 25px;
            background: #ffffffee;
            box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        }
        .category-box {
            background: linear-gradient(-45deg, #bbdefb, #e3f2fd);

            color: #0d47a1;
            border-left: 8px solid #2196f3;
            padding: 20px;
            border-radius: 12px;
            font-size: 22px;
            font-weight: 600;
        }
        .footer {
            text-align: center;
            margin-top: 40px;
            color: #777;
            font-size: 14px;
        }
        .sample-btn {
            border-radius: 10px;
        }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_news_model():
    model = load_model("best_model.h5")
    with open("news_classification_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_news_model()

label_map = {
    0: "🌍 World",
    1: "🏅 Sports",
    2: "💼 Business",
    3: "🔬 Sci/Tech"
}

st.markdown('<div class="main-title">📰 News Headline Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Classify news headlines into World, Sports, Business, or Sci/Tech categories.</div>',
            unsafe_allow_html=True)


st.subheader("🧪 Try a sample headline:")

if "sample_text" not in st.session_state:
    st.session_state.sample_text = ""

col1, col2 = st.columns(2)

with col1:
    if st.button("🌍 UN warns of global climate emergency", key="s1"):
        st.session_state.sample_text = "UN warns of global climate emergency"

with col2:
    if st.button("🏅 India wins T20 series after thrilling final", key="s2"):
        st.session_state.sample_text = "India wins T20 series after thrilling final"

col3, col4 = st.columns(2)

with col3:
    if st.button("💼 Tesla stock rises after new AI update", key="s3"):
        st.session_state.sample_text = "Tesla stock rises after new AI update"

with col4:
    if st.button("🔬 NASA releases new Mars rover images", key="s4"):
        st.session_state.sample_text = "NASA releases new Mars rover images"

st.subheader("✍️ Enter a headline for classification:")

headline_text = st.text_area(
    "",
    value=st.session_state.sample_text,
    placeholder="Example: 'Apple launches next-generation iPhone'",
    height=120
)

def predict_category(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=70)
    preds = model.predict(padded)[0]

    class_id = np.argmax(preds)
    confidence = preds[class_id]

    return label_map[class_id], round(float(confidence) * 100, 2)

if st.button("🔍 Classify Headline", use_container_width=True):
    if headline_text.strip() == "":
        st.warning("⚠️ Please enter a headline first.")
    else:
        category, confidence = predict_category(headline_text)

        st.markdown(f"""
            <div class="category-box">
                Predicted Category: {category}
            </div>
        """, unsafe_allow_html=True)

        st.write(f"### Confidence: {confidence}%")
        st.progress(confidence / 100)
