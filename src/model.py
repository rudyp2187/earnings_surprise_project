import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, stratify=y, random_state=42)
    # Baseline
    lr = LogisticRegression(max_iter=200, n_jobs=None)  # liblinear if binary small
    lr.fit(X_train, y_train)
    p_lr = lr.predict_proba(X_test)[:,1]
    # Tree
    xgb = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=42, objective='binary:logistic', eval_metric='logloss'
    )
    xgb.fit(X_train, y_train)
    p_xgb = xgb.predict_proba(X_test)[:,1]
    metrics = {
        'lr_auc': roc_auc_score(y_test, p_lr),
        'xgb_auc': roc_auc_score(y_test, p_xgb),
        'lr_brier': brier_score_loss(y_test, p_lr),
        'xgb_brier': brier_score_loss(y_test, p_xgb),
        'lr_f1': f1_score(y_test, (p_lr>=0.5).astype(int)),
        'xgb_f1': f1_score(y_test, (p_xgb>=0.5).astype(int)),
        'baseline_accuracy': accuracy_score(y_test, (p_lr>=0.5).astype(int)),
    }
    return {'lr': lr, 'xgb': xgb, 'metrics': metrics, 'X_test': X_test, 'y_test': y_test, 'p_lr': p_lr, 'p_xgb': p_xgb}
