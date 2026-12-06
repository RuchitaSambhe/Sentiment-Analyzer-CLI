import joblib

# 1. Load the saved model
model = joblib.load("sentiment_model.pkl")

print("\nSENTIMENT ANALYZER")
print("------------------")
print("Enter a sentence to analyze.")
print("Type 'exit' to quit.\n")

# 2. Get sentences from the user
while True:
    sentence = input("Enter a sentence: ").strip()

    if sentence.lower() == "exit":
        print("Sentiment analyzer closed.")
        break

    if not sentence:
        print("Please enter a sentence.")
        continue

    # 3. Predict sentiment
    prediction = model.predict([sentence])[0]

    # 4. Display the result
    print("Sentiment:", prediction.upper())
    print()
