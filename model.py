import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

import config


def prepare_train_test_split(df, feature_cols=None, target_col="default"):
    feature_cols = feature_cols or config.MODEL_FEATURES
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )


def fit_scaler(X_train):
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def scale_features(scaler, X):
    return pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)


def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(
        max_iter=1000, random_state=config.RANDOM_STATE, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=config.RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train):
    if not XGBOOST_AVAILABLE:
        raise ImportError("xgboost is not installed")
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=config.RANDOM_STATE,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    start = time.time()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    elapsed = time.time() - start

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "inference_seconds": round(elapsed, 4),
    }


def compare_models(results_dict):
    rows = []
    for name, metrics in results_dict.items():
        row = {"model": name}
        row.update(metrics)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return df


def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(model_path_or_raise(path))


def model_path_or_raise(path):
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def train_all_models(df, feature_cols=None):
    feature_cols = feature_cols or config.MODEL_FEATURES
    X_train, X_test, y_train, y_test = prepare_train_test_split(df, feature_cols)

    scaler = fit_scaler(X_train)
    X_train_scaled = scale_features(scaler, X_train)
    X_test_scaled = scale_features(scaler, X_test)

    trained_models = {}
    results = {}

    logreg = train_logistic_regression(X_train_scaled, y_train)
    trained_models["logistic_regression"] = logreg
    results["logistic_regression"] = evaluate_model(logreg, X_test_scaled, y_test)

    rf = train_random_forest(X_train, y_train)
    trained_models["random_forest"] = rf
    results["random_forest"] = evaluate_model(rf, X_test, y_test)

    if XGBOOST_AVAILABLE:
        xgb = train_xgboost(X_train, y_train)
        trained_models["xgboost"] = xgb
        results["xgboost"] = evaluate_model(xgb, X_test, y_test)

    comparison = compare_models(results)

    return {
        "models": trained_models,
        "scaler": scaler,
        "comparison": comparison,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "feature_cols": feature_cols,
    }


def persist_pipeline(training_output):
    save_model(training_output["models"]["logistic_regression"], config.MODEL_PATHS["logistic_regression"])
    save_model(training_output["models"]["random_forest"], config.MODEL_PATHS["random_forest"])
    if "xgboost" in training_output["models"]:
        save_model(training_output["models"]["xgboost"], config.MODEL_PATHS["xgboost"])
    save_model(training_output["scaler"], config.SCALER_PATH)


def predict_default_probability(model, X_row, model_name, scaler=None):
    if model_name == "logistic_regression" and scaler is not None:
        X_row = scale_features(scaler, X_row)
    return float(model.predict_proba(X_row)[:, 1][0])


def _get_shap_explainer(model, model_name, background):
    if not SHAP_AVAILABLE:
        raise ImportError("shap is not installed")

    if model_name in ("random_forest", "xgboost"):
        return shap.TreeExplainer(model)
    if model_name == "logistic_regression":
        return shap.LinearExplainer(model, background)
    return shap.Explainer(model, background)


def compute_shap_values(model, X, model_name, background):
    explainer = _get_shap_explainer(model, model_name, background)
    shap_values = explainer(X)
    return shap_values


def explain_single_prediction(model, X_row, model_name, background):
    shap_values = compute_shap_values(model, X_row, model_name, background)

    values = shap_values.values
    if values.ndim == 3:
        values = values[:, :, 1]

    contributions = dict(zip(X_row.columns, values[0]))
    contributions = dict(sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True))

    return {
        "base_value": float(np.atleast_1d(shap_values.base_values)[0]),
        "contributions": {k: round(float(v), 4) for k, v in contributions.items()},
    }


def calibrate_clearscore_weights(model, model_name, feature_names):
    if model_name == "logistic_regression":
        raw_importance = dict(zip(feature_names, np.abs(model.coef_[0])))
    elif model_name in ("random_forest", "xgboost"):
        raw_importance = dict(zip(feature_names, model.feature_importances_))
    else:
        raise ValueError(f"unsupported model_name: {model_name}")

    structure = config.CLEARSCORE_STRUCTURE
    calibrated = {}

    for group_name, group in structure.items():
        component_names = list(group["components"].keys())
        group_importances = {c: raw_importance.get(c, 0.0) for c in component_names}
        total = sum(group_importances.values())

        if total <= 0:
            calibrated[group_name] = {
                "weight": group["weight"],
                "components": group["components"],
            }
            continue

        calibrated[group_name] = {
            "weight": group["weight"],
            "components": {c: round(v / total, 4) for c, v in group_importances.items()},
        }

    return calibrated


def _normalize_feature(name, value):
    low, high = config.FEATURE_NORMALIZATION_RANGES[name]
    normalized = (value - low) / (high - low) if high != low else 0.0
    normalized = max(0.0, min(1.0, normalized))

    if config.FEATURE_POLARITY[name] < 0:
        normalized = 1 - normalized

    return normalized


def compute_clearscore_index(features, weights=None):
    weights = weights or config.CLEARSCORE_STRUCTURE

    group_scores = {}
    for group_name, group in weights.items():
        component_score = 0.0
        for component_name, component_weight in group["components"].items():
            raw_value = features.get(component_name, 0.0)
            normalized = _normalize_feature(component_name, raw_value)
            component_score += normalized * component_weight
        group_scores[group_name] = component_score

    total_score = sum(
        group_scores[group_name] * group["weight"] for group_name, group in weights.items()
    )

    index_value = round(total_score * 100, 1)

    return {
        "index": index_value,
        "risk_band": get_risk_band(index_value),
        "group_scores": {k: round(v * 100, 1) for k, v in group_scores.items()},
    }


def get_risk_band(index_value):
    for low, high, label in config.CLEARSCORE_RISK_BANDS:
        if low <= index_value < high:
            return label
    return config.CLEARSCORE_RISK_BANDS[-1][2]