import os
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix
)
from sklearn.model_selection import cross_val_score, KFold
from typing import Dict, Any, List, Optional

def get_cv_scorer(metric: str) -> str:
    key = (metric or '').strip().lower()
    mapping = {
        'accuracy': 'accuracy',
        'f1': 'f1_weighted',
        'precision': 'precision_weighted',
        'recall': 'recall_weighted',
        'r2': 'r2',
        'mae': 'neg_mean_absolute_error',
        'mse': 'neg_mean_squared_error',
        'rmse': 'neg_root_mean_squared_error',
    }
    if key not in mapping:
        raise ValueError(f"Unsupported metric: '{metric}'")
    return mapping[key]

def evaluate_model(model, X, y, metric: str, cv_folds: int = 5) -> float:
    key = (metric or '').strip().lower()
    scorer = get_cv_scorer(key)
    n_jobs = 1 if (os.environ.get('VERCEL') or os.environ.get('AWS_LAMBDA_FUNCTION_NAME')) else -1
    try:
        scores = cross_val_score(
            model, X, y, cv=cv_folds, scoring=scorer, n_jobs=n_jobs, error_score='raise'
        )
        score = float(np.mean(scores))
    except Exception:
        kf = KFold(n_splits=max(2, min(cv_folds, 3)), shuffle=True, random_state=42)
        scores = cross_val_score(
            model, X, y, cv=kf, scoring=scorer, n_jobs=n_jobs, error_score='raise'
        )
        score = float(np.mean(scores))
    if np.isnan(score) or np.isinf(score):
        raise ValueError(f"Evaluation produced invalid score ({score}) for metric '{key}'")
    if key in ('mae', 'mse', 'rmse'):
        score = abs(score)
    return round(score, 6)

def evaluate_on_test(
    model, X_train, X_test, y_train, y_test, metric: str, problem_type: str
) -> Dict[str, Any]:
    key = (metric or '').strip().lower()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    result = {}
    if problem_type == 'classification':
        result['accuracy'] = round(float(accuracy_score(y_test, y_pred)), 6)
        result['f1'] = round(float(f1_score(y_test, y_pred, average='weighted', zero_division=0)), 6)
        result['precision'] = round(float(precision_score(y_test, y_pred, average='weighted', zero_division=0)), 6)
        result['recall'] = round(float(recall_score(y_test, y_pred, average='weighted', zero_division=0)), 6)
        cm = confusion_matrix(y_test, y_pred)
        result['confusion_matrix'] = cm.tolist()
        result['actual_vs_predicted'] = [
            {'actual': float(a), 'predicted': float(p)}
            for a, p in zip(y_test[:50], y_pred[:50])
        ]
    else:
        result['mae'] = round(float(mean_absolute_error(y_test, y_pred)), 6)
        result['mse'] = round(float(mean_squared_error(y_test, y_pred)), 6)
        result['rmse'] = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 6)
        result['r2'] = round(float(r2_score(y_test, y_pred)), 6)
        result['actual_vs_predicted'] = [
            {'actual': float(a), 'predicted': float(p)}
            for a, p in zip(y_test[:50], y_pred[:50])
        ]
    
    if key not in result:
        raise ValueError(f"Unsupported metric '{metric}' for problem type '{problem_type}'")
    result['primary_metric'] = key
    result['primary_score'] = result[key]
    return result

def get_feature_importance(model, feature_names: List[str]) -> Optional[Dict[str, float]]:
    if hasattr(model, 'feature_importances_'):
        fi = dict(zip(feature_names, model.feature_importances_.tolist()))
        return dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
    if hasattr(model, 'coef_'):
        coef = model.coef_
        if coef.ndim > 1:
            coef = np.abs(coef).mean(axis=0)
        fi = dict(zip(feature_names, np.abs(coef).tolist()))
        return dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
    return None
