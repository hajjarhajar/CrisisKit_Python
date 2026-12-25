from pathlib import Path
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)
TARGETS = ["water", "food", "shelter", "medical_help", "search_and_rescue", "floods", "storm", "fire", "earthquake", "cold"]

def load_split(filename):
    path = DATA / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in ["message", *TARGETS] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {filename}: {missing}")
    df = df.dropna(subset=["message"])
    df = df[df["message"].astype(str).str.strip().ne("")]
    return df

def main():
    train = load_split("disaster_response_training.csv")
    valid = load_split("disaster_response_validation.csv")
    test = load_split("disaster_response_test.csv")
    X_train, y_train = train.message.astype(str), train[TARGETS].fillna(0).astype(int)
    X_valid, y_valid = valid.message.astype(str), valid[TARGETS].fillna(0).astype(int)
    X_test, y_test = test.message.astype(str), test[TARGETS].fillna(0).astype(int)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1,2), min_df=2, max_features=80000, sublinear_tf=True)),
        ("classifier", OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced")))
    ])
    print("Training CrisisKit multi-label NLP classifier...")
    model.fit(X_train, y_train)
    for split_name, X, y in [("Validation", X_valid, y_valid), ("Test", X_test, y_test)]:
        predictions = model.predict(X)
        print(f"\n{split_name} classification report:")
        print(classification_report(y, predictions, target_names=TARGETS, zero_division=0))
        print(f"{split_name} micro F1: {f1_score(y, predictions, average='micro', zero_division=0):.3f}")
    output = MODELS / "crisis_model.joblib"
    joblib.dump({"model": model, "labels": TARGETS}, output)
    print(f"\nModel saved: {output}")

if __name__ == "__main__":
    main()
