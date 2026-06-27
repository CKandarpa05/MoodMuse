import pandas as pd
import joblib
import re

from sentence_transformers import SentenceTransformer
from transformers import pipeline

print("Loading dataset...")

df = pd.read_csv("data/spotify_songs_clean.csv")


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text


df["clean_lyrics"] = df["lyrics"].apply(clean_text)


print("Loading Sentence-BERT...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


print("Generating embeddings...")

embeddings = embedding_model.encode(
    df["clean_lyrics"].tolist(),
    show_progress_bar=True
)


print("Loading emotion model...")

emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base"
)


print("Generating emotion labels...")

df["emotion"] = df["clean_lyrics"].apply(
    lambda x: emotion_model(x[:512])[0]["label"]
)


print("Saving cache...")


joblib.dump(
    embeddings,
    "cache/song_embeddings.pkl"
)

joblib.dump(
    df,
    "cache/processed_dataframe.pkl"
)
# ======================================================
# Build emotion-based audio profiles
# ======================================================

audio_columns = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "track_popularity"
]

print("Building emotion audio profiles...")

emotion_profiles = (
    df
    .groupby("emotion")[audio_columns]
    .mean()
)

joblib.dump(
    emotion_profiles,
    "cache/emotion_profiles.pkl"
)

print("Emotion profiles saved!")