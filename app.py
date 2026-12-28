import os
import sys

import cv2
import numpy as np
import streamlit as st

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.inference import load_model, enhance

st.set_page_config(page_title="Underwater Image Enhancer", layout="wide")
st.title("🌊 Underwater Image Enhancement")


@st.cache_resource
def get_model():
    return load_model()


model, device = get_model()

with st.sidebar:
    st.header("Settings")
    max_side = st.slider("Processing size (longest side, px)", 512, 1536, 768, step=128,
                         help="Larger = more detail but slower and more VRAM. Around 768 matches how the model was trained.")
    tta = st.checkbox("Flip averaging (slower, slightly smoother)", value=False)
    strength = st.slider("Enhancement strength", 0.0, 1.0, 1.0, step=0.05,
                         help="1.0 = full model output. Lower blends back toward the original.")

uploaded = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    data = np.frombuffer(uploaded.read(), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Could not read that image.")
        st.stop()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    with st.spinner("Enhancing..."):
        enhanced = enhance(model, device, rgb, max_side=max_side, tta=tta)

    if strength < 1.0:
        enhanced = (rgb.astype(np.float32) * (1 - strength)
                    + enhanced.astype(np.float32) * strength).round().astype(np.uint8)

    col1, col2 = st.columns(2)
    with col1:
        st.header("Original")
        st.image(rgb)
    with col2:
        st.header("Enhanced")
        st.image(enhanced)

    ok, buf = cv2.imencode(".png", cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
    if ok:
        st.download_button("Download enhanced image", buf.tobytes(),
                           file_name="enhanced.png", mime="image/png")