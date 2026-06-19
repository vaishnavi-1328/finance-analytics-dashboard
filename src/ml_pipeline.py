import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

MODELS_DIR = Path(__file__).parent.parent / "models"


def _train_churn(churn_df: pd.DataFrame) -> tuple:
    features = [
        "tenure_months", "last_aum", "aum_growth_pct",
        "support_tickets", "login_frequency", "has_referred",
        "fico_score", "dti_ratio",
    ]
    X = churn_df[features].fillna(0)
    y = churn_df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    return model, proba, importance, round(auc, 4)


def _train_credit(credit_df: pd.DataFrame) -> tuple:
    features = ["fico_score", "dti_ratio", "loan_amount", "income", "employment_years"]
    X = credit_df[features].fillna(0)
    y = credit_df["approved"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    return model, proba, importance, round(auc, 4)


def _train_segments(churn_df: pd.DataFrame) -> tuple:
    features = ["last_aum", "tenure_months", "login_frequency", "support_tickets"]
    X = churn_df[features].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)

    # Name clusters based on their centroid characteristics
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=features)
    segment_map = {}
    sorted_by_aum = centers["last_aum"].argsort().values
    names = ["Dormant", "Starter", "Growth", "Premium"]
    for rank, cluster_id in enumerate(sorted_by_aum):
        segment_map[cluster_id] = names[rank]

    return model, np.array([segment_map[l] for l in labels])


def run_pipeline(data: dict, save_models: bool = True) -> dict:
    MODELS_DIR.mkdir(exist_ok=True)

    churn_model, churn_proba, churn_importance, churn_auc = _train_churn(data["churn"])
    credit_model, credit_proba, credit_importance, credit_auc = _train_credit(data["credit"])
    segment_model, segments = _train_segments(data["churn"])

    data["churn"] = data["churn"].copy()
    data["churn"]["ml_churn_prob"] = churn_proba
    data["churn"]["segment"] = segments

    data["credit"] = data["credit"].copy()
    data["credit"]["approval_probability"] = credit_proba

    results = {
        **data,
        "churn_importance": churn_importance,
        "credit_importance": credit_importance,
        "metrics": {
            "churn_auc": churn_auc,
            "credit_auc": credit_auc,
        },
    }

    if save_models:
        joblib.dump(churn_model, MODELS_DIR / "churn_model.pkl")
        joblib.dump(credit_model, MODELS_DIR / "credit_model.pkl")
        joblib.dump(segment_model, MODELS_DIR / "segment_model.pkl")

    return results


if __name__ == "__main__":
    from generate_data import generate_all
    data = generate_all(save=False)
    results = run_pipeline(data)
    print("Churn AUC:", results["metrics"]["churn_auc"])
    print("Credit AUC:", results["metrics"]["credit_auc"])
    print(results["churn"]["segment"].value_counts())
