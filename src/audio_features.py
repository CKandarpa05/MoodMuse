import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

print("Loading dataset...")

df = pd.read_csv("data/spotify_songs_clean.csv")

# Features describing how a song sounds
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

print("Normalizing audio features...")

scaler = MinMaxScaler()

audio_vectors = scaler.fit_transform(df[audio_columns])

joblib.dump(audio_vectors, "cache/audio_vectors.pkl")
joblib.dump(scaler, "cache/audio_scaler.pkl")

print("Audio features cached successfully!")
print(audio_vectors.shape)