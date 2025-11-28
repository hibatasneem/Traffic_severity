import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_and_select(X, y, random_state=42):
    # Simple train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_state)
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=200, random_state=random_state)
    }
    best_model = None
    best_score = -1
    results = {}
    for name, model in models.items():
        # 5-fold CV f1_macro
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1_macro', n_jobs=-1)
        mean_score = scores.mean()
        results[name] = float(mean_score)
        if mean_score > best_score:
            best_score = mean_score
            best_model = model
    # Fit best model on full training set
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    test_f1 = f1_score(y_test, y_pred, average='macro')
    report = classification_report(y_test, y_pred)
    return best_model, results, float(test_f1), report, (X_train, X_test, y_train, y_test, y_pred)