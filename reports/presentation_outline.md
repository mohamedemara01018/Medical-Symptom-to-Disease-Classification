# Presentation Outline

## Slide 1: Title

Medical Symptom-to-Disease Classification

Team project using machine learning and natural language processing.

## Slide 2: Problem Statement

Patients describe symptoms in free text. The project predicts the most likely disease category from that symptom description.

## Slide 3: Dataset

- Dataset: `Symptom2Disease.csv`
- Records: 1,200
- Disease classes: 24
- Samples per class: 50
- Input: symptom text
- Output: disease label

## Slide 4: Exploratory Data Analysis

- The dataset is balanced.
- Each disease class has the same number of records.
- Text length varies by symptom description.
- Most frequent words and n-grams are analyzed.

## Slide 5: Preprocessing

- Removed extra CSV index column.
- Removed missing values.
- Lowercased text.
- Removed symbols and numbers.
- Tokenized text.
- Removed stop words.
- Lemmatized words.
- Normalized whitespace.

## Slide 6: Feature Engineering

TF-IDF vectorization converts symptom text into numerical features. The project uses unigrams and bigrams to capture both individual symptom words and short symptom phrases. Extra text features include word count, character count, punctuation count, and average word length.

## Slide 7: Models

Compared seven machine learning models:

- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes
- KNN
- Decision Tree
- Random Forest
- AdaBoost

GridSearchCV and cross-validation are used for tuning.

## Slide 8: Evaluation Metrics

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Classification report
- Confusion matrix

## Slide 9: Application

A Gradio app allows users to enter symptoms and get a disease prediction.

The app can also show confidence and an optional cloud LLM explanation.

## Slide 10: Conclusion

The project demonstrates a complete NLP classification pipeline from dataset loading and preprocessing to model training, evaluation, saving, and deployment.

## Slide 11: Limitation

This project is for educational use only and should not be used for real medical diagnosis.
