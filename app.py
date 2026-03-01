from flask import *
import pandas as pd
import json
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load Excel file
data = pd.read_excel("convo.xlsx")

# Convert to lowercase
data["user_input"] = data["user_input"].str.lower()

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():

    # Load previous chat from hidden field
    chat_data = request.form.get("chat_data")

    if chat_data:
        chat = json.loads(chat_data)
    else:
        chat = []

    if request.method == "POST":

        qts = request.form.get("qts", "").strip().lower()

        if qts != "":

            # Prepare text data
            texts = [qts] + data["user_input"].tolist()

            cv = CountVectorizer()
            vector = cv.fit_transform(texts)
            cs = cosine_similarity(vector)

            score = cs[0][1:]
            data["score"] = score * 100

            result = data.sort_values(by="score", ascending=False)
            result = result[result.score > 10]

            if len(result) == 0:
                ans = "Sorry, I don't know the answer."
            else:
                ans = result.head(1)["bot_response"].values[0]

            # Append conversation
            chat.append({"sender": "user", "text": qts})
            chat.append({"sender": "bot", "text": ans})

    return render_template("home.html", chat=chat)


if __name__ == "__main__":
    app.run(debug=True)