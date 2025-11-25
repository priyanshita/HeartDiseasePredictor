# Heart Disease Prediction (Student Project)

A Python-based machine learning project that predicts the presence of heart disease using clinical features.
This project follows the UCI Heart Disease (Cleveland) dataset format and builds train/test pipelines,
model evaluation, and visualization to generate a project-ready deliverable.

## Features
- Load and preprocess the heart disease CSV data
- Train Logistic Regression and Random Forest classifiers
- Evaluate using accuracy, precision, recall, F1-score, ROC AUC
- Save models and generate plots (ROC curve, confusion matrix)
- Export a report (report.md) ready to convert to PDF

## Technologies
- Python 3.8+
- pandas, numpy, scikit-learn, matplotlib, joblib

## How to Run
```bash
pip install -r requirements.txt
python src/main.py
```

## Output
- Trained models in models/
- Evaluation metrics printed to terminal and saved to reports/
- Plots saved to reports/ (ROC, confusion matrix)
- report.md — project report ready for PDF conversion
