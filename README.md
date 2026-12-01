# JobTrap — Fake Job Advertisement Detection

Academic prototype using NLP and a Bidirectional LSTM (BiLSTM).

## Setup
Python 3.10/3.11 recommended.
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset
Obtain the Employment Scam Aegean Dataset (EMSCAD), commonly distributed as `fake_job_postings.csv`. Check the dataset's original licence and terms before reuse. Put the CSV in `data/fake_job_postings.csv`. Expected target: `fraudulent` (0 legitimate, 1 fraudulent).

Default text fields: `title,company_profile,description,requirements,benefits`. If yours differ, use `--text-columns`.

## Train
```bash
python train.py --csv data/fake_job_postings.csv --epochs 8
```
Training uses a stratified holdout split and class-weighted loss. Review precision, recall, F1, confusion matrix, ROC-AUC and PR-AUC; do not rely on accuracy alone.

## Run
```bash
streamlit run app.py
```
The app requires trained files in `artifacts/`.

## Deployment
Push the project to GitHub and deploy `app.py` using Streamlit Community Cloud. Include trained artifacts in the repository (subject to dataset/model licence and file-size limits). Test the deployed URL with real examples before claiming deployment is complete.

## Limitations
The model may not generalize to all countries, languages, platforms or emerging scam tactics. A prediction is not proof of fraud or legitimacy. Verify employers independently. Check dataset terms before redistribution or commercial use.
