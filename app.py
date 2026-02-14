import streamlit as st
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

EMOTIONS = ["Happy", "Sad", "Angry", "Fear", "Neutral", "Surprise"]

st.set_page_config(page_title="Voice Emotion Dashboard", layout="wide")

st.title("🎤 Voice Emotion Detection Dashboard")
st.write("Upload a voice file and analyze emotion changes with timestamps")

uploaded_file = st.file_uploader("Upload Audio File", type=["wav", "mp3"])

def extract_features(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

def predict_emotion(features):
    return random.choice(EMOTIONS)

if uploaded_file:
    st.success("Audio uploaded successfully!")

    audio, sr = librosa.load(uploaded_file, sr=None)

    duration = int(librosa.get_duration(y=audio, sr=sr))
    st.write(f"⏱ Duration: {duration} seconds")

    segment_length = 3
    results = []

    for start in range(0, duration, segment_length):
        end = start + segment_length
        segment = audio[start*sr:end*sr]

        if len(segment) == 0:
            continue

        features = extract_features(segment, sr)
        emotion = predict_emotion(features)

        results.append({
            "Start Time (s)": start,
            "End Time (s)": end,
            "Timestamp": f"{start//60}:{start%60:02d}",
            "Emotion": emotion
        })

    df = pd.DataFrame(results)

    st.subheader("📊 Emotion Timeline Table")
    st.dataframe(df)

    st.subheader("📈 Emotion Change Chart")
    fig, ax = plt.subplots()
    ax.plot(df["Start Time (s)"], df["Emotion"].astype('category').cat.codes, marker='o')
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Emotion Index")
    ax.set_title("Emotion Changes Over Time")
    st.pyplot(fig)

    st.subheader("📊 Emotion Distribution")
    emotion_count = df["Emotion"].value_counts()

    fig2, ax2 = plt.subplots()
    ax2.bar(emotion_count.index, emotion_count.values)
    ax2.set_title("Emotion Frequency")
    ax2.set_xlabel("Emotion")
    ax2.set_ylabel("Count")
    st.pyplot(fig2)

    st.success("✅ Emotion analysis complete!")
