from pathlib import Path
import json
import urllib.request
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA_DIR, MODEL_DIR, REPORT_DIR = ROOT / "data", ROOT / "models", ROOT / "reports"
DATA_DIR.mkdir(exist_ok=True); MODEL_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)
CSV_PATH = DATA_DIR / "heart.csv"
DATA_URLS = [
    "https://raw.githubusercontent.com/xpy-10/DataSet/main/heart.csv",
    "https://gist.githubusercontent.com/kengz/e4849ec4f3aca4ae054b38e1410a76d5/raw/heart.csv",
]
FEATURES = ["Age","Sex","ChestPainType","RestingBP","Cholesterol","FastingBS","RestingECG","MaxHR","ExerciseAngina","Oldpeak","ST_Slope"]
TARGET = "HeartDisease"
EXPECTED = FEATURES + [TARGET]

def load_data():
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH)
    last_error = None
    for url in DATA_URLS:
        try:
            print(f"Téléchargement du dataset depuis {url}")
            with urllib.request.urlopen(url, timeout=25) as response:
                content = response.read()
            CSV_PATH.write_bytes(content)
            return pd.read_csv(CSV_PATH)
        except Exception as exc:
            last_error = exc
    raise FileNotFoundError(
        "heart.csv introuvable et téléchargement automatique impossible. "
        "Téléchargez le dataset Kaggle https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction "
        "puis placez heart.csv dans le dossier data/. Dernière erreur: " + str(last_error)
    )

def build_pipeline(X, estimator):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)])
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])

def main():
    df = load_data()
    missing_cols = sorted(set(EXPECTED) - set(df.columns))
    if missing_cols:
        raise ValueError(f"Colonnes absentes du CSV: {missing_cols}")
    df = df[EXPECTED].copy()
    df = df.drop_duplicates()
    for col in ["RestingBP", "Cholesterol"]:
        df.loc[df[col] == 0, col] = np.nan
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    candidates = {
        "Régression logistique": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Arbre de décision": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_split=5,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, estimator in candidates.items():
        pipe = build_pipeline(X_train, estimator)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "Modèle": name, "F1_CV_moyen": float(scores.mean()), "F1_CV_ecart_type": float(scores.std()),
            "Accuracy": float(accuracy_score(y_test, pred)),
            "Precision": float(precision_score(y_test, pred, zero_division=0)),
            "Recall": float(recall_score(y_test, pred, zero_division=0)),
            "F1-score": float(f1_score(y_test, pred, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_test, proba))
        })
        fitted[name] = pipe
    results = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
    best_name = results.iloc[0]["Modèle"]
    best_model = fitted[best_name]
    best_pred = best_model.predict(X_test)
    bundle = {
        "pipeline": best_model, "model_name": best_name, "features": FEATURES,
        "target": TARGET, "metrics": results.iloc[0].to_dict(),
        "class_labels": {0: "Pas de maladie détectée par le modèle", 1: "Signal positif prédit par le modèle"}
    }
    joblib.dump(bundle, MODEL_DIR / "heart_disease_model.joblib")
    results.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    (REPORT_DIR / "classification_report.txt").write_text(
        classification_report(y_test, best_pred, zero_division=0), encoding="utf-8"
    )
    cm = confusion_matrix(y_test, best_pred).tolist()
    summary = {"dataset_rows_after_duplicates": int(len(df)), "features": FEATURES,
               "target": TARGET, "best_model": best_name, "metrics": bundle["metrics"],
               "confusion_matrix": cm, "test_size": 0.2, "random_state": 42}
    (REPORT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nComparaison des modèles :")
    print(results.round(4).to_string(index=False))
    print(f"\nMeilleur modèle selon le F1-score : {best_name}")
    print("Modèle sauvegardé dans models/heart_disease_model.joblib")
    print("Rapports disponibles dans reports/")

if __name__ == "__main__":
    main()
