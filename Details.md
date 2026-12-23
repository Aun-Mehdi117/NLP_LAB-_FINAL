# US Airline Tweet Sentiment Classifier

NLP Semester Project: Multiclass Text Classification and Deployment

**Student:** Aun Mehdi (FA24-BBD-020)

A complete NLP pipeline that classifies a tweet about a US airline as negative, neutral or positive, served by a Streamlit web application.

## Dataset

- **Name:** Twitter US Airline Sentiment
- **Size:** 14,640 tweets, 15 columns, February 2015
- **Input column:** `text`
- **Target column:** `airline_sentiment`
- **Classes (3):** negative (9,178), neutral (3,099), positive (2,363)
- **Airlines (6):** United, US Airways, American, Southwest, Delta, Virgin America

## Pipeline

1. **Data checks:** no missing values in the two columns used; 36 duplicate rows in the raw file.
2. **Cleaning:** lowercasing, HTML decoding, removal of URLs, @mentions, punctuation and digits, stopword removal (negations such as "not" are kept) and lemmatization. Removing empty and duplicate texts leaves 13,992 tweets.
3. **Split:** 80% train, 20% test, stratified, `random_state=42`.
4. **Representation:** TF-IDF, unigrams and bigrams, up to 20,000 features, `min_df=2`, fitted on training data only.
5. **Models:** Multinomial Naive Bayes, Logistic Regression and Linear SVM (the last two with balanced class weights).
6. **Selection:** macro F1 from 5-fold cross-validation on the training set.

## Results (test set, 2,799 tweets)

| Model | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|
| Multinomial Naive Bayes | 69.99% | 62.17% | 45.80% |
| Logistic Regression | 76.53% | 77.15% | 70.68% |
| Linear SVM (selected) | 78.85% | 78.42% | 71.26% |

Always predicting "negative" would score 64.45% accuracy.

**Saved model:** the Linear SVM is calibrated so the app can show confidence scores. The calibrated version scores **78.96% accuracy and 69.78% macro F1**.

**Limitations:** neutral is the hardest class (recall 46%). The data is imbalanced, comes from one month in 2015 and is in English, and the model does not reliably detect sarcasm.

## Project structure

```
.
├── app.py
├── preprocess.py
├── requirements.txt
├── NLP_Project_Text_Classification.ipynb
├── Details.md
├── Links.txt
├── model/      best_model.pkl, tfidf_vectorizer.pkl
├── dataset/    US_Airlines_Sentiment_Tweets.csv
└── results/    class_distribution.png, model_comparison.png, confusion_matrices.png
```

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the NLTK data, so an internet connection is needed once. The model was trained with scikit-learn 1.6.1.
