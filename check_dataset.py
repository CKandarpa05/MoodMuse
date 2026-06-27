import pandas as pd

df = pd.read_csv("data/spotify_songs_clean.csv")

features = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "track_popularity"
]

print(df[features].describe())
