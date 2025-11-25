from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib, os

def train_models(X_train, y_train, models_dir='models'):
    os.makedirs(models_dir, exist_ok=True)
    models = {}
    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    joblib.dump(lr, os.path.join(models_dir, 'logistic_regression.joblib'))
    models['logistic'] = lr

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, os.path.join(models_dir, 'random_forest.joblib'))
    models['random_forest'] = rf

    return models
