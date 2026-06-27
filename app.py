from flask import Flask, request, render_template

from src.recommender import recommend
from src.explainer import explain

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():

    songs = None

    if request.method == "POST":

        user_input = request.form["emotion"]

        songs = recommend(user_input)

        # Generate explanations for every recommendation
        songs["explanation"] = songs.apply(
            lambda row: explain(row),
            axis=1
        )

    return render_template(
        "index.html",
        songs=songs
    )


if __name__ == "__main__":
    app.run(debug=True)