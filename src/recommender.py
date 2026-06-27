import joblib
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import pipeline
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================================
# LOAD CACHE
# ==========================================================

print("Loading cached data...")

df = joblib.load("cache/processed_dataframe.pkl")
song_vecs = joblib.load("cache/song_embeddings.pkl")
audio_vectors = joblib.load("cache/audio_vectors.pkl")
scaler = joblib.load("cache/audio_scaler.pkl")
emotion_profiles = joblib.load("cache/emotion_profiles.pkl")


# ==========================================================
# LOAD MODELS
# ==========================================================

print("Loading AI models...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base"
)

print("MoodMuse is ready!")


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def detect_user_emotion(text):
    """Predict the user's emotion."""
    return emotion_model(text)[0]["label"]


def semantic_similarity(user_input):
    """Compute semantic similarity between user input and all song lyrics."""
    user_vec = embedding_model.encode([user_input])

    return cosine_similarity(
        user_vec,
        song_vecs
    )[0]


def audio_similarity(emotion):
    """
    Compare songs using the average audio profile
    of the detected emotion.
    """

    if emotion in emotion_profiles.index:
        profile = emotion_profiles.loc[emotion].values
    else:
        profile = emotion_profiles.mean().values

    # Normalize using the same scaler used for songs
    profile = scaler.transform([profile])

    return cosine_similarity(
        profile,
        audio_vectors
    )[0]


# ==========================================================
# MAIN RECOMMENDER
# ==========================================================

def recommend(user_input):

    # Detect user's emotion
    emotion = detect_user_emotion(user_input)

    # Compute similarity scores
    semantic_score = semantic_similarity(user_input)
    audio_score = audio_similarity(emotion)

    emotion_score = (
        df["emotion"] == emotion
    ).astype(int).values

    popularity_score = (
        df["track_popularity"] / 100
    ).values

    # Hybrid recommendation score
    final_score = (
        0.55 * semantic_score +
        0.20 * emotion_score +
        0.15 * audio_score +
        0.10 * popularity_score
    )

    # Top 5 recommendations
    top_indices = final_score.argsort()[-5:][::-1]

    results = df.iloc[top_indices].copy()

    # Save scores for Explainable AI
    results["semantic_score"] = semantic_score[top_indices]
    results["audio_score"] = audio_score[top_indices]
    results["emotion_score"] = emotion_score[top_indices]
    results["final_score"] = final_score[top_indices]

    return results[
        [
            "track_name",
            "track_artist",
            "playlist_genre",
            "track_popularity",
            "emotion",
            "semantic_score",
            "audio_score",
            "emotion_score",
            "final_score",
        ]
    ]