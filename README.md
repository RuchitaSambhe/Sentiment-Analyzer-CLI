# Sentiment Analyzer CLI

## Project Overview
This project is a command-line sentiment analyzer that classifies user-input sentences as positive or negative using Natural Language Processing (NLP) and Machine Learning.

The model uses TF-IDF to convert text into numerical features and Logistic Regression to classify sentiment.

## Objectives
- Accept sentences through the command line.
- Convert text into numerical features using TF-IDF.
- Classify sentiment as positive or negative.
- Save and load a trained machine learning model.

## Technologies Used
- Python
- Scikit-learn
- Joblib

## Project Structure
```text
Sentiment-Analyzer-CLI/
├── train_model.py
├── sentiment_cli.py
└── sentiment_model.pkl
```

## How It Works
1. Prepare a small labeled dataset of positive and negative sentences.
2. Convert text into numerical features using TF-IDF.
3. Train a Logistic Regression classifier.
4. Save the trained model.
5. Load the saved model in the CLI tool.
6. Accept a sentence from the user and display its predicted sentiment.

## Installation
Install the required libraries:

```bash
pip install pandas scikit-learn joblib
```

## How to Run

### 1. Train the model
```bash
python train_model.py
```

### 2. Start the CLI
```bash
python sentiment_cli.py
```

Enter a sentence when prompted. The tool will display either `POSITIVE` or `NEGATIVE`.

Type `exit` to close the tool.

## Conclusion
This project demonstrates a basic NLP workflow using TF-IDF and Logistic Regression to classify text sentiment through a command-line interface.
