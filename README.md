# CrisisKit — Python Edition

A Python-first emergency preparedness application inspired by the original CrisisKit interface. It includes a dashboard, offline survival guides, a persistent emergency-kit checklist, and a bilingual emergency-message classifier.

## Features
- Navy/orange CrisisKit dashboard and navigation inspired by the original project.
- Survival guides for floods, earthquakes, fire, storms, power outages, and extreme cold.
- Emergency kit checklist persisted in a local SQLite database.
- Multi-label NLP classifier trained locally with TF-IDF + One-vs-Rest Logistic Regression.
- English classification and French-to-English translation using the pretrained Helsinki-NLP/opus-mt-fr-en model.
- Local analysis history. No Gemini, Firebase AI Logic, or generative AI API is used.

## Important distinction about the AI
The project's emergency-category classifier is trained from the Disaster Response Messages dataset. The French translation component is a separate pretrained translation model downloaded from Hugging Face on first use. It is not a classifier trained by this project. French classification quality must be evaluated independently before any real-world use.

## Setup (Windows PowerShell)
Run these commands from the project folder:

```powershell
python -m pip install -r requirements.txt
```

Place the three dataset CSV files in `data/`:
- `disaster_response_training.csv`
- `disaster_response_validation.csv`
- `disaster_response_test.csv`

Train the classifier:

```powershell
python train_model.py
```

The trained artifact is saved to `models/crisis_model.joblib`.

Launch the app:

```powershell
python -m streamlit run app.py
```

Then open the local URL printed in the terminal (normally http://localhost:8501).

## Updating an existing CrisisKit_Python folder
Extract this archive over the existing project folder and choose **replace files** when Windows asks. Do not delete the existing `data/` or `models/` folders: they contain your dataset and trained model. This update archive intentionally does not include the dataset or model binary. If `models/crisis_model.joblib` is absent, rerun `python train_model.py` after confirming the CSV files are in `data/`.

## AI categories
water, food, shelter, medical_help, search_and_rescue, floods, storm, fire, earthquake, cold.

## Safety
CrisisKit is an educational preparedness tool. The classifier predicts text categories; it does not assess actual severity, confirm that an emergency is occurring, provide real-time local alerts, or contact emergency services. It can make mistakes. In immediate danger, contact local emergency services and follow official instructions.

## Dataset attribution
Disaster Response Messages dataset by Robert Munro (2012), sourced from https://github.com/rmunro/disaster_response_messages. Verify and retain the dataset's license and attribution requirements when redistributing data or model artifacts.
