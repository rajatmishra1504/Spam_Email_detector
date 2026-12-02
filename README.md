# Spam / Ham Message Detector

An NLP and machine-learning project based on the original Colab notebook using TF-IDF and Logistic Regression. The improved training pipeline compares Logistic Regression, Multinomial Naive Bayes and Linear SVM.

## Quick start
Use Python 3.11 or 3.12.

```bash
git clone https://github.com/rajatmishra1504/Spam_Email_detector.git
cd Spam_Email_detector
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python predict.py "Congratulations! Claim your cash prize."
python -m unittest -v
```

To use the original notebook's CSV instead of downloading the public UCI dataset:
```bash
python train.py --data mail_data.csv
```
Expected columns: Category (ham/spam) and Message. Do not commit private email datasets.

## Methodology
- Remove missing and empty rows, case/whitespace-normalized duplicates and conflicting labels.
- Stratified 80/20 split with seed 3. Fit TF-IDF only on training folds.
- Three-fold stratified grid search, selecting by spam-class F1; evaluate once on the held-out test split.
- Report accuracy, per-class precision/recall/F1, confusion matrix and cross-validation F1.
- Persist a single fitted pipeline and metrics under artifacts/ (ignored by Git).
- Tests cover training, serialization, predictions, duplicate/conflict removal and input validation using synthetic messages.

## Original notebook results
The uploaded notebook recorded 96.70% training accuracy and 96.59% testing accuracy. These are historical, not independently reproduced or comparable to the improved split. See the revised notebook for an interactive walkthrough. New metrics are written by train.py; no real-data performance is claimed until a training run completes.

## Dataset and limitations
The original CSV was not supplied. By default the code downloads the public SMS Spam Collection, Almeida and Hidalgo (2011), UCI Machine Learning Repository, https://doi.org/10.24432/C5CC84 (CC BY 4.0). It contains SMS rather than full email, so this is a text-classification prototype, not a production email security system. It does not inspect attachments, sender metadata, phishing links or email headers. Never load untrusted joblib files. Keep evaluation data separate and review uncertain classifications manually.
