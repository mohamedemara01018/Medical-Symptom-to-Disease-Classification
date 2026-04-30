"""Optional cloud LLM explanation helpers."""

from __future__ import annotations

import os


PROMPT_TEMPLATE = """Explain why the following symptom description may be classified as the predicted disease.
Use simple reasoning and remind the user that this is not a medical diagnosis.

Symptoms: {text}
Prediction: {label}
Confidence: {score}
"""


def explain_prediction(text: str, label: str, score: float | None = None) -> str:
    """Return an optional LLM explanation using the first configured provider."""
    prompt = PROMPT_TEMPLATE.format(
        text=text,
        label=label,
        score="not available" if score is None else f"{score:.2%}",
    )

    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        client = OpenAI()
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""

    if os.getenv("GROQ_API_KEY"):
        from groq import Groq

        client = Groq()
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""

    if os.getenv("ANTHROPIC_API_KEY"):
        from anthropic import Anthropic

        client = Anthropic()
        response = client.messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            max_tokens=300,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    return (
        "LLM explanation is optional. Add OPENAI_API_KEY, GROQ_API_KEY, or "
        "ANTHROPIC_API_KEY to enable cloud-generated reasoning."
    )
