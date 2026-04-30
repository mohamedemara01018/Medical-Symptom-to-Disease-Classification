"""Gradio interface for Medical Symptom-to-Disease Classification."""

from __future__ import annotations

from pathlib import Path
import sys

import gradio as gr
import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
sys.path.append(str(PROJECT_ROOT / "src"))

from llm import explain_prediction


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run `python src/train_ml.py` first to create "
            "`models/best_model.joblib`."
        )
    return joblib.load(MODEL_PATH)


model = None


def _rank_predictions(model, symptoms: str) -> tuple[str, float | None, dict[str, float]]:
    prediction = model.predict([symptoms])[0]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([symptoms])[0]
        classes = model.classes_
        ranked = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
        top_label, top_score = ranked[0]
        return str(top_label), float(top_score), {str(label): float(score) for label, score in ranked[:5]}

    if hasattr(model, "decision_function") and hasattr(model, "classes_"):
        scores = np.asarray(model.decision_function([symptoms])).reshape(-1)
        exp_scores = np.exp(scores - np.max(scores))
        probabilities = exp_scores / exp_scores.sum()
        ranked = sorted(zip(model.classes_, probabilities), key=lambda item: item[1], reverse=True)
        top_label, top_score = ranked[0]
        return str(top_label), float(top_score), {str(label): float(score) for label, score in ranked[:5]}

    return str(prediction), None, {str(prediction): 1.0}


def predict_disease(symptoms: str, use_llm: bool) -> tuple[dict[str, float], str]:
    """Predict disease from a free-text symptom description."""
    global model
    symptoms = symptoms.strip()
    if not symptoms:
        return {}, "Please enter a symptom description."

    if model is None:
        model = load_model()

    label, score, ranked = _rank_predictions(model, symptoms)
    explanation = explain_prediction(symptoms, label, score) if use_llm else (
        "LLM explanation is turned off. Enable it with the checkbox and configure an API key."
    )
    return ranked, explanation


demo = gr.Interface(
    fn=predict_disease,
    inputs=[
        gr.Textbox(
            lines=6,
            label="Symptoms",
            placeholder="Example: I have itchy red skin, dry scaly patches, and joint pain...",
        ),
        gr.Checkbox(label="Use cloud LLM explanation", value=False),
    ],
    outputs=[
        gr.Label(label="Top disease predictions"),
        gr.Textbox(label="Explanation", lines=7),
    ],
    title="Medical Symptom-to-Disease Classification",
    description=(
        "Enter a patient's symptom description to predict a disease class. "
        "This educational demo is not medical advice."
    ),
    examples=[
        ["I have a headache, nausea, blurred vision, and sensitivity to light.", False],
        ["My skin is red, itchy, dry, and covered with scaly patches.", False],
        ["I have burning urination, frequent urge to urinate, and lower abdominal pain.", False],
    ],
)


if __name__ == "__main__":
    demo.launch(share=True)
