# Medical Symptom-to-Disease Classification Report

## Problem Statement

The goal of this project is to classify a disease from a free-text symptom description. This is a supervised multi-class classification problem because each training example has symptom text and one known disease label.

## Dataset Description

The dataset used is `Symptom2Disease.csv`.

- Number of records: 1,200
- Number of classes: 24
- Records per class: 50
- Feature column: `text`
- Target column: `label`

Because every disease has the same number of records, the dataset is balanced. This helps avoid a model that only performs well on majority classes.

## Data Preprocessing

The preprocessing pipeline:

- Removes the extra unnamed CSV index column.
- Drops missing values.
- Converts text to lowercase.
- Removes punctuation, digits, URLs, HTML, and special characters.
- Tokenizes using NLTK.
- Removes English stop words.
- Lemmatizes words using WordNet.
- Normalizes extra whitespace.

## Feature Engineering

Text is transformed using TF-IDF vectorization. The project uses unigrams and bigrams so that both single medical words and short symptom phrases can influence predictions.

Additional features are also used:

- Word count
- Character count
- Punctuation count
- Average word length

## Models

Seven models are compared:

- Logistic Regression
- Linear Support Vector Machine
- Multinomial Naive Bayes
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- AdaBoost

Models are tuned with GridSearchCV and 3-fold cross-validation. The final model is selected based on macro F1-score because all classes are equally important.

## Evaluation

The project reports:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- ROC-AUC when the trained model supports probability or decision scores
- Classification report
- Confusion matrix
- Model comparison table
- Cross-validation macro F1-score

Run `python src/train_ml.py` to generate the final metrics in the `reports/` folder.

## Deployment

A Gradio interface is provided in `app_gradio.py`. It allows a user to type symptoms and receive the predicted disease class, confidence scores, and an optional cloud LLM explanation.

## Limitations

The dataset is small and simplified. The model should be used only for academic demonstration, not real medical decision-making.
