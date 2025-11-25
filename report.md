# Heart Disease Prediction - Project Report

## Cover Page
**Project Title:** Heart Disease Prediction  
**Author:** Priyanshita Singh  
**Course:** Python Programming / Machine Learning
**Institution:** VITyarthi / VIT Bhopal University  
**Date:** 25/11/2025

---

## 1. Introduction
This project builds classifiers to predict the presence of heart disease using clinical features commonly found in the UCI Heart Disease (Cleveland) dataset. It demonstrates data preprocessing, model training, evaluation, and visualization.

## 2. Problem Statement
Predict whether a patient has heart disease (binary target) using features such as age, sex, chest pain type, blood pressure, cholesterol, maximum heart rate, etc.

## 3. Objectives
- Load and validate heart dataset
- Train and compare baseline classifiers (Logistic Regression, Random Forest)
- Evaluate models with appropriate metrics and visualizations
- Prepare project report and artifacts for submission

## 4. Functional Requirements
- Data loading & preprocessing
- Model training & persistence
- Evaluation metrics and plots
- Report generation

## 5. Non-Functional Requirements
- Performance: training should complete within reasonable time on CPU for small datasets
- Reproducibility: use a fixed random_state where applicable
- Explainability: save feature importances for Random Forest
- Maintainability: modular code with clear responsibilities

## 6. Dataset
The project follows the widely used UCI Heart Disease (Cleveland) attribute set (14 attributes). For reference, see the UCI repository.
(Cite: UCI Machine Learning Repository - Heart Disease).

## 7. System Architecture
- Data -> Preprocess -> Train -> Evaluate -> Report/Save artifacts (models, plots, results)

## 8. Implementation Details
File listing and brief explanation:
- src/data_loader.py — loads and sanitizes CSV
- src/preprocess.py — scaling and train/test split
- src/trainer.py — trains logistic regression & random forest
- src/evaluator.py — computes metrics
- src/visualizer.py — generates ROC and confusion plots
- src/main.py — orchestrates execution

## 9. Sample Outputs
(Run the code to generate plots and results; include screenshots in final PDF)

## 10. Testing
- Test for missing values and column presence
- Unit tests suggested for evaluate_model

## 11. Future Enhancements
- Hyperparameter tuning (GridSearchCV)
- Use SHAP or permutation importance for interpretability
- Deploy as a Flask API with a demo UI

## 12. References
- UCI Machine Learning Repository: Heart Disease dataset
- scikit-learn documentation
