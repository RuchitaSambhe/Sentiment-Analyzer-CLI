from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# 1. Create a small labeled training dataset
sentences = [
    "I love this product",
    "This is amazing",
    "I am very happy",
    "The service was excellent",
    "This is wonderful",
    "I really enjoyed it",
    "The experience was great",
    "Absolutely fantastic",
    "I am satisfied with the result",
    "This is the best",
    "The food was delicious",
    "I would recommend this",
    "I hate this product",
    "This is terrible",
    "I am very disappointed",
    "The service was awful",
    "This is horrible",
    "I really disliked it",
    "The experience was bad",
    "Absolutely useless",
    "I am unhappy with the result",
    "This is the worst",
    "The food was disgusting",
    "I would not recommend this",
    "The product works perfectly",
    "I am pleased with the purchase",
    "The quality is excellent",
    "The product broke immediately",
    "I regret buying this",
    "The quality is very poor"
]

labels = [
    "positive", "positive", "positive", "positive", "positive",
    "positive", "positive", "positive", "positive", "positive",
    "positive", "positive",
    "negative", "negative", "negative", "negative", "negative",
    "negative", "negative", "negative", "negative", "negative",
    "negative", "negative",
    "positive", "positive", "positive",
    "negative", "negative", "negative"
]

# 2. Create an NLP pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 3. Train the model
model.fit(sentences, labels)

# 4. Save the trained model
joblib.dump(model, "sentiment_model.pkl")

print("Sentiment model trained and saved successfully!")
