import pandas as pd

# Load dataset
df = pd.read_csv("data/spotify_songs.csv")

print("Original shape:", df.shape)

# Keep only English songs
df = df[df["language"] == "en"]

# Remove rows with missing lyrics
df = df.dropna(subset=["lyrics"])

# Remove duplicate songs
df = df.drop_duplicates(subset=["track_name", "track_artist"])

print("Cleaned shape:", df.shape)

# Save cleaned dataset
df.to_csv("data/spotify_songs_clean.csv", index=False)

print("\n Clean dataset saved successfully!")