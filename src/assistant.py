from functools import lru_cache
from pathlib import Path
import joblib

LABEL_NAMES = {
    "water": "Water / Besoin d'eau",
    "food": "Food / Nourriture",
    "shelter": "Shelter / Abri",
    "medical_help": "Medical help / Aide médicale",
    "search_and_rescue": "Search and rescue / Recherche et sauvetage",
    "floods": "Flood / Inondation",
    "storm": "Storm / Tempête",
    "fire": "Fire / Incendie",
    "earthquake": "Earthquake / Séisme",
    "cold": "Extreme cold / Froid extrême",
}

@lru_cache(maxsize=1)
def _load_classifier(model_path: str):
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or "model" not in artifact or "labels" not in artifact:
        raise ValueError("The model file has an unexpected format. Please retrain it with this project's train_model.py.")
    return artifact["model"], artifact["labels"]

@lru_cache(maxsize=1)
def _load_translator():
    # A pretrained translation model; it is not the project's trained classifier.
    from transformers import MarianMTModel, MarianTokenizer
    name = "Helsinki-NLP/opus-mt-fr-en"
    tokenizer = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name)
    model.eval()
    return tokenizer, model

def translate_french_to_english(text: str) -> str:
    import torch
    tokenizer, model = _load_translator()
    batch = tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.inference_mode():
        generated = model.generate(**batch, max_length=512)
    return tokenizer.decode(generated[0], skip_special_tokens=True)

def model_status(model_path: Path) -> bool:
    return model_path.exists()

def analyze_message(message: str, language: str, model_path: Path, threshold: float = 0.35):
    if not message or not message.strip():
        raise ValueError("Please enter a message.")
    model, labels = _load_classifier(str(model_path.resolve()))
    processed = translate_french_to_english(message.strip()) if language == "Français" else message.strip()
    probabilities = model.predict_proba([processed])[0]
    score_rows = [(LABEL_NAMES.get(label, label), float(score)) for label, score in zip(labels, probabilities)]
    detected = [LABEL_NAMES.get(label, label) for label, score in zip(labels, probabilities) if float(score) >= threshold]
    return {"categories": detected, "scores": score_rows, "translated_text": processed if language == "Français" else ""}
