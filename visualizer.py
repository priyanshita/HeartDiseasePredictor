import matplotlib.pyplot as plt, os
from sklearn.metrics import roc_curve, auc, ConfusionMatrixDisplay

def plot_roc(model, X_test, y_test, out_dir='reports'):
    os.makedirs(out_dir, exist_ok=True)
    if not hasattr(model, 'predict_proba'):
        return None
    probs = model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0,1],[0,1], linestyle='--')
    plt.title(f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    out = os.path.join(out_dir, 'roc_curve.png')
    plt.savefig(out)
    plt.close()
    return out

def plot_confusion(cm, out_dir='reports'):
    os.makedirs(out_dir, exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    out = os.path.join(out_dir, 'confusion_matrix.png')
    plt.savefig(out)
    plt.close()
    return out
