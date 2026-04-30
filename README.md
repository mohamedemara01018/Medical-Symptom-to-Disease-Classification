# Medical Symptom-to-Disease Classification

This project builds a machine learning classifier that predicts a disease label from a natural-language symptom description. The selected dataset is `Symptom2Disease.csv`, which contains 1,200 balanced records across 24 disease classes.

## Project Structure

```text
Project/
  app_gradio.py
  data/Symptom2Disease.csv
  models/
  notebooks/main.ipynb
  reports/
  src/
    preprocessing.py
    download_data.py
    features.py
    evaluate.py
    llm.py
    train_ml.py
    utils.py
  requirements.txt
```

## Dataset

- Input column: `text`
- Target column: `label`
- Records: 1,200
- Classes: 24
- Samples per class: 50

The task is multi-class text classification. Each row contains symptoms written in English and one disease label.

Optional Kaggle API download:

```bash
python src/download_data.py
```

This requires a configured Kaggle API token. The project also works directly with the already downloaded `data/Symptom2Disease.csv` file.

## Methodology

1. Load and clean the dataset.
2. Explore shape, data types, missing values, duplicates, class distribution, text length, frequent words, and n-grams.
3. Split data into stratified train/test sets.
4. Preprocess text with lowercase conversion, noise removal, tokenization, stop-word removal, and lemmatization.
5. Convert text to numerical features with TF-IDF unigrams/bigrams plus word count, character count, punctuation count, and average word length.
6. Train and tune Logistic Regression, Linear SVM, Multinomial Naive Bayes, KNN, Decision Tree, Random Forest, and AdaBoost with GridSearchCV.
7. Select the best model using macro F1-score.
8. Save the trained model, metrics, classification report, and confusion matrix.
9. Provide a Gradio app for interactive prediction, confidence, and optional LLM explanation.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train and evaluate models:

```bash
python src/train_ml.py
```

Run the interactive app:

```bash
python app_gradio.py
```

Open the local URL printed by Gradio in your browser.

Optional cloud LLM explanation:

```bash
set OPENAI_API_KEY=your_key_here
```

You can also use `GROQ_API_KEY` or `ANTHROPIC_API_KEY`.

## Google Colab Notes

Upload this project folder to Colab or Google Drive, install `requirements.txt`, run `notebooks/main.ipynb`, then run the Gradio cell or `app_gradio.py` with `share=True` if your instructor requires a public Colab link.

## Outputs

After training, the project creates:

- `models/best_model.joblib`
- `models/metadata.json`
- `reports/model_comparison.csv`
- `reports/classification_report.txt`
- `reports/confusion_matrix.png`

## Important Note

This is an educational machine learning project. Predictions are not medical advice and must not be used as a replacement for professional diagnosis.
