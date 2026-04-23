import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("spam.csv")

# Split data
X = data["text"]
y = data["label"]

# Convert text to numbers
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vectorized, y)

# Test input
while True:
    msg = input("\nEnter message (type 'exit' to stop): ")
    if msg.lower() == "exit":
        break
    
    msg_vector = vectorizer.transform([msg])
    prediction = model.predict(msg_vector)
    
    if prediction[0] == "spam":
        print("🚨 SPAM")
    else:
        print(" ✅ NOT SPAM")