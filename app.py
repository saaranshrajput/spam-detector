from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

data = pd.read_csv("spam.csv")
X = data["text"]
y = data["label"]

vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vectorized, y)

@app.route("/")
def welcome():
    return render_template("welcome.html")

@app.route("/detector", methods=["GET", "POST"])
def home():
    result = None 
    message = ""
    if request.method == "POST":
        message = request.form["message"]
        msg_vector = vectorizer.transform([message])
        prediction = model.predict(msg_vector)
        probability = model.predict_proba(msg_vector)
        if prediction[0] == "spam":
            confidence = round(probability[0][1] * 100, 2)
            result = f"SPAM ({confidence}%)"
        else:
            confidence = round(probability[0][0] * 100, 2)
            result = f"NOT SPAM ({confidence}%)"

    return render_template("index.html", result=result, message=message)

if __name__ == "__main__":
    app.run(debug=True)