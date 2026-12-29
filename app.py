from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "heart_disease_model.joblib"
app = Flask(__name__)

def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/health")
def health():
    bundle = load_bundle()
    return jsonify({"status": "ok" if bundle else "model_not_trained",
                    "message": "API disponible" if bundle else "Lancez python train_model.py avant l'API"})

@app.post("/api/predict")
def predict():
    bundle = load_bundle()
    if bundle is None:
        return jsonify({"error": "Modèle absent. Exécutez python train_model.py."}), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Envoyez un objet JSON."}), 400
    features = bundle["features"]
    missing = [col for col in features if col not in payload]
    if missing:
        return jsonify({"error": "Champs manquants", "missing_fields": missing}), 400
    try:
        row = pd.DataFrame([{col: payload[col] for col in features}], columns=features)
        prediction = int(bundle["pipeline"].predict(row)[0])
        probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
        return jsonify({
            "prediction": prediction,
            "label": "Signal positif prédit" if prediction == 1 else "Pas de signal positif prédit",
            "probability_class_1": round(probability, 4),
            "model": bundle["model_name"],
            "notice": "Résultat pédagogique uniquement — ne constitue pas un diagnostic médical."
        })
    except Exception as exc:
        return jsonify({"error": f"Données invalides : {exc}"}), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
