import streamlit as st
from gradio_client import Client

st.set_page_config(page_title="Arabic Intent Classification", page_icon="💬", layout="centered")
st.title("Arabic Question Intent Classification")
st.caption("Qwen2.5-14B-Instruct · Few-shot prompting + rules · 14 intents")
st.markdown("Enter an Arabic question to identify its intent and receive a short explanation.")
a, b, c = st.columns(3)
a.metric("Recorded test accuracy", "79.40%")
b.metric("Macro F1", "76.72%")
c.metric("Test questions", "500")
st.caption("Metrics are from the final academic test run, not from this live input.")

@st.cache_resource
def get_client(url):
    return Client(url, verbose=False)

with st.form("classification"):
    question = st.text_area("السؤال باللغة العربية", max_chars=1000, placeholder="ما الفرق بين الذكاء الاصطناعي وتعلم الآلة؟")
    submitted = st.form_submit_button("تصنيف السؤال", type="primary")

if submitted:
    question = question.strip()
    if not question:
        st.warning("برجاء إدخال سؤال.")
    else:
        try:
            backend_url = st.secrets["backend_url"]
        except (FileNotFoundError, KeyError):
            st.error("GPU backend is not configured. Add backend_url to Streamlit Secrets.")
        else:
            try:
                with st.spinner("جاري تحليل السؤال..."):
                    intent, explanation = get_client(backend_url).predict(question, api_name="/classify")
                st.success(f"التصنيف المتوقع: {intent}")
                st.markdown("**تفسير التصنيف**")
                st.write(explanation)
            except Exception:
                st.cache_resource.clear()
                st.error("The GPU backend is unavailable. Start Run_GPU_Backend.ipynb and update the share URL in Secrets.")
st.divider()
st.caption("Sarah Hassan Mostafa · Zizi Mostafa Alassal · Sara Mohamed Abdelhakam")
