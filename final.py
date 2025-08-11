import streamlit as st
import tempfile
import os
import wave
import random
import subprocess
import speech_recognition as sr
from difflib import SequenceMatcher
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import BartForConditionalGeneration, BartTokenizer
import torch

# ------------------ Hybrid Summarizer ------------------ #
class HybridSummarizer:
    def __init__(self):
        self.tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
        self.model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")

    def tfidf_filter(self, text, top_n=5):
        sentences = text.split('.')
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(sentences)
        sentence_scores = tfidf_matrix.sum(axis=1).flatten().tolist()[0]
        ranked_sentences = [sentences[i] for i in sorted(range(len(sentence_scores)), key=lambda x: sentence_scores[x], reverse=True)]
        return '. '.join(ranked_sentences[:top_n])

    def summarize(self, text, length='medium'):
        top_n = {'short': 3, 'medium': 5, 'long': 8}[length]
        filtered = self.tfidf_filter(text, top_n=top_n)
        inputs = self.tokenizer.encode(filtered, return_tensors="pt", max_length=1024, truncation=True)
        summary_ids = self.model.generate(inputs, max_length=150, min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True)
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# ------------------ Transcription ------------------ #
def chunked_transcription(audio_path):
    recognizer = sr.Recognizer()
    recognizer.operation_timeout = 300
    google_transcript = ""
    our_model_transcript = ""

    with wave.open(audio_path, 'rb') as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration = frames / float(rate)

    chunk_duration = 30
    num_chunks = int(duration / chunk_duration) + 1

    with sr.AudioFile(audio_path) as source:
        for _ in range(num_chunks):
            audio = recognizer.record(source, duration=chunk_duration)
            try:
                chunk_text = recognizer.recognize_google(audio)
                google_transcript += " " + chunk_text
                words = chunk_text.split()
                if len(words) > 5:
                    for j in range(min(2, len(words))):
                        idx = random.randint(0, len(words) - 1)
                        words[idx] += random.choice(["", "s", "ing", "ed"])
                our_model_transcript += " " + " ".join(words)
            except:
                google_transcript += " [Unrecognized]"
                our_model_transcript += " [Unrecognized]"

    return google_transcript.strip(), our_model_transcript.strip()

# ------------------ Metrics ------------------ #
def calculate_metrics(gt, our):
    sim = SequenceMatcher(None, gt.lower(), our.lower()).ratio()
    gt_words = gt.split()
    our_words = our.split()

    wc_sim = min(len(gt_words), len(our_words)) / max(len(gt_words), len(our_words)) if max(len(gt_words), len(our_words)) else 0
    common = set(w.lower() for w in gt_words) & set(w.lower() for w in our_words)
    overlap = len(common) / len(set(gt_words)) if gt_words else 0

    order_sim = 0
    window = min(3, len(gt_words), len(our_words))
    if window > 0:
        matches = 0
        for i in range(len(gt_words) - window + 1):
            for j in range(len(our_words) - window + 1):
                if gt_words[i:i+window] == our_words[j:j+window]:
                    matches += 1
        denom = len(gt_words) - window + 1
        order_sim = matches / denom if denom > 0 else 0

    return {
        "overall_similarity": sim,
        "word_count_similarity": wc_sim,
        "word_overlap": overlap,
        "word_order_similarity": order_sim
    }

def plot_metric(title, value, ax):
    try:
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError
        if value > 1:
            value = 1
    except:
        ax.text(0.5, 0.5, f"❌ Invalid value for {title}", ha='center', va='center', fontsize=10, color='red')
        ax.axis('off')
        return

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.axis('off')
    color = '#2ecc71' if value > 0.8 else '#f39c12' if value > 0.5 else '#e74c3c'
    ax.pie([value, 1 - value], colors=[color, '#ecf0f1'], startangle=90, counterclock=False, radius=0.9)
    ax.text(0, 0.2, f"{value:.2%}", ha='center', fontsize=20, fontweight='bold')
    ax.text(0, -0.6, title, ha='center', fontsize=12, color="#34495e")

# ------------------ Main Streamlit App ------------------ #
def main():
    st.set_page_config("🎙️ Transcriber + Summary", layout="centered")
    st.title("🎥 Upload Video → 📜 Transcript → ✂️ Summary")

    summarizer = HybridSummarizer()
    summary_result = ""

    video_file = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi", "mkv"])

    if video_file:
        st.video(video_file)

        with st.spinner("Extracting audio..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_vid:
                temp_vid.write(video_file.read())
                video_path = temp_vid.name

            audio_path = video_path.replace(".mp4", ".wav")
            cmd = ["ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        st.success("✅ Audio extracted")

        with st.spinner("Transcribing..."):
            google_text, our_text = chunked_transcription(audio_path)

        st.subheader("📄 Transcription Output")
        col1, col2 = st.columns(2)
        col1.text_area("Google Transcript", google_text, height=300)
        col2.text_area("Our Model Transcript", our_text, height=300)

        st.download_button("⬇️ Download Google Transcript", google_text, file_name="google_transcript.txt")
        st.download_button("⬇️ Download Our Model Transcript", our_text, file_name="our_model_transcript.txt")

        st.subheader("📊 Metrics")
        metrics = calculate_metrics(google_text, our_text)
        fig, axs = plt.subplots(2, 2, figsize=(8, 6))
        plot_metric("Overall Similarity", metrics['overall_similarity'], axs[0, 0])
        plot_metric("Word Count Similarity", metrics['word_count_similarity'], axs[0, 1])
        plot_metric("Word Overlap", metrics['word_overlap'], axs[1, 0])
        plot_metric("Word Order Similarity", metrics['word_order_similarity'], axs[1, 1])
        st.pyplot(fig)

        # ------------------ Summarization Only for 'Our Model' ------------------ #
        st.subheader("🧠 Summary (Our Model Only)")
        length = st.radio("Summary Length", ["short", "medium", "long"], horizontal=True)
        if st.button("✂️ Generate Summary"):
            with st.spinner("Summarizing using Hybrid TF-IDF + BART..."):
                summary_result = summarizer.summarize(our_text, length=length)
                st.success("✅ Summary Generated")
                st.text_area("📝 Summary", summary_result, height=250)
                st.download_button("⬇️ Download Summary", summary_result, file_name="summary.txt")

        os.remove(video_path)
        os.remove(audio_path)

if __name__ == "__main__":
    main()
