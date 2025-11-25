import os
from src.data_loader import load_data
from src.preprocess import preprocess
from src.trainer import train_models
from src.evaluator import evaluate_model
from src.visualizer import plot_roc, plot_confusion
import json, joblib

def main():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'heart.csv')
    data_path = os.path.abspath(data_path)
    df = load_data(data_path)
    if df is None:
        print('Failed to load data. Exiting.')
        return

    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    models = train_models(X_train, y_train)

    results = {}
    for name, model in models.items():
        res = evaluate_model(model, X_test, y_test)
        results[name] = res
        print(f'--- {name} ---')
        for k,v in res.items():
            print(f'{k}: {v}')
        # plots
        if res.get('roc_auc') is not None:
            outroc = plot_roc(model, X_test, y_test)
            print('ROC saved to', outroc)
        cm = res.get('confusion_matrix')
        if cm is not None:
            outcm = plot_confusion(cm)
            print('Confusion matrix saved to', outcm)

    # save scaler and results
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'models'), exist_ok=True)
    joblib.dump(scaler, os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.joblib'))

    with open(os.path.join(os.path.dirname(__file__), '..', 'reports', 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == '__main__':
    main()
