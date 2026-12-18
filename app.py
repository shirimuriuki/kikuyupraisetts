import streamlit as st
import torch
from transformers import VitsModel, AutoTokenizer
import numpy as np
import soundfile as sf
import io

st.set_page_config(page_title="Kikuyu Praise TTS", page_icon="🎤", layout="centered")

st.title("🎤 Kikuyu Praise Music Helper")
st.write("Generate fluent Kikuyu speech with different voices. Perfect for creating praise & worship music.")

@st.cache_resource
def load_model():
    model_name = "AI4Agric/kikuyu-multispeaker-tts-v1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = VitsModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# Voice selection
voice_options = {
    "Voice 1": 0,
    "Voice 2": 1,
    "Voice 3": 2,
    "Voice 4": 3,
    "Voice 5": 4,
    "Voice 6": 5,
    "Voice 7": 6,
    "Voice 8": 7,
    "Voice 9": 8,
    "Voice 10": 9
}

selected_voice = st.selectbox(
    "Choose a Voice",
    options=list(voice_options.keys()),
    index=0
)

speaker_id = voice_options[selected_voice]

text = st.text_area(
    "Enter Kikuyu text (or paste lyrics here)",
    placeholder="Example: Ngai nĩ mwega, nĩndamũgoocaga...",
    height=150
)

if st.button("Generate Speech", type="primary"):
    if text.strip():
        with st.spinner(f"Generating speech with {selected_voice}..."):
            inputs = tokenizer(text.strip(), return_tensors="pt")
            with torch.no_grad():
                output = model(**inputs, speaker_id=speaker_id).waveform
            audio = output.squeeze().cpu().numpy()
            sampling_rate = model.config.sampling_rate

            # Create audio buffer
            buffer = io.BytesIO()
            sf.write(buffer, audio, sampling_rate, format="WAV")
            buffer.seek(0)

            st.success(f"Generated with {selected_voice}")
            st.audio(buffer, format="audio/wav")
            
            st.download_button(
                label="Download Audio",
                data=buffer,
                file_name=f"kikuyu_{selected_voice.replace(' ', '_').lower()}.wav",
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
4. Paste it above, choose a voice, and generate the audio.
""")

st.caption("Open source • Multi-speaker Kikuyu TTS • For personal praise music creation")
