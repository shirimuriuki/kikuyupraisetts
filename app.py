import streamlit as st
import torch
from transformers import VitsModel, AutoTokenizer
import numpy as np
import soundfile as sf
import io

st.set_page_config(page_title="Kikuyu Praise TTS", page_icon="🎤")

st.title("🎤 Kikuyu Praise Music Helper")
st.write("Type Kikuyu text and hear fluent pronunciation. Built for creating Kikuyu praise & worship music. Fully open source.")

@st.cache_resource
def load_model():
    model_name = "gateremark/kikuyu-tts-v1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = VitsModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

text = st.text_area(
    "Enter Kikuyu text (or paste lyrics here)",
    placeholder="Example: Ngai nĩ mwega, nĩndamũgoocaga...",
    height=150
)

if st.button("Generate Speech", type="primary"):
    if text.strip():
        with st.spinner("Generating Kikuyu speech..."):
            inputs = tokenizer(text.strip(), return_tensors="pt")
            with torch.no_grad():
                output = model(**inputs).waveform
            audio = output.squeeze().cpu().numpy()
            sampling_rate = model.config.sampling_rate

            # Create audio buffer
            buffer = io.BytesIO()
            sf.write(buffer, audio, sampling_rate, format="WAV")
            buffer.seek(0)

            st.audio(buffer, format="audio/wav")
            st.download_button(
                label="Download Audio",
                data=buffer,
                file_name="kikuyu_speech.wav",
                mime="audio/wav"
            )
    else:
        st.warning("Please enter some Kikuyu text first.")

st.markdown("---")
st.subheader("How to create Kikuyu praise lyrics")
st.markdown("""
1. Think of a theme (God’s love, thanksgiving, Jesus is King, healing, etc.).
2. Copy one of these prompts into ChatGPT, Grok, Claude, or Gemini:

**Prompt 1:**  
Write a short Christian praise song chorus and two verses in Kikuyu language (Gĩkũyũ). Theme: Thanksgiving to God. Use simple, singable language. Include the Kikuyu text and English translation.

**Prompt 2:**  
Create Kikuyu gospel lyrics about the power of the name of Jesus. Make it suitable for praise and worship. Provide Kikuyu + English side by side.

3. Copy only the Kikuyu part.
4. Paste it in the box above and generate the audio.
""")

st.caption("Open source • Powered by community fine-tuned MMS model • For personal praise music creation")
