import pandas as pd

def load_data(path):
    try:
        df = pd.read_csv(path)
        expected = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','target']
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise ValueError(f'Missing expected columns: {missing}')
        df = df.fillna(df.median(numeric_only=True))
        return df
    except Exception as e:
        print('Error loading file:', e)
        return None
