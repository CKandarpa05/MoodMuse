def explain(song):

    reasons = []

    if song["emotion_score"] == 1:
        reasons.append(
            f"Detected mood: {song['emotion'].title()}"
        )

    if song["semantic_score"] > 0.75:
        reasons.append(
            "Lyrics closely match your feelings."
        )

    elif song["semantic_score"] > 0.55:
        reasons.append(
            "Lyrics are somewhat similar to your input."
        )

    if song["audio_score"] > 0.80:
        reasons.append(
            "Audio features strongly match your mood."
        )

    elif song["audio_score"] > 0.60:
        reasons.append(
            "Audio characteristics are a good match."
        )

    if song["track_popularity"] > 80:
        reasons.append(
            "Popular and highly rated song."
        )

    return reasons