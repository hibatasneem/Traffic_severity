from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import os
import joblib

def evaluate(model, X_test, y_test, label_encoder=None, save_dir=None):
    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred, average='macro')
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(model, os.path.join(save_dir, 'best_model.pkl'))
        if label_encoder is not None:
            joblib.dump(label_encoder, os.path.join(save_dir, 'label_encoder.pkl'))
        # save confusion matrix plot
        plt.figure(figsize=(6,5))
        plt.imshow(cm, interpolation='nearest')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.colorbar()
        plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
        plt.close()
    return float(f1), report, cm