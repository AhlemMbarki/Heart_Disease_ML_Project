# Heart Disease Prediction — Mini-projet Machine Learning

Projet construit avec le dataset **Heart Failure Prediction** de Fedesoriano (Kaggle), le même dataset que le notebook Kaggle fourni.

## Contenu
- `notebook.ipynb` : analyse exploratoire, préparation, entraînement, comparaison et évaluation.
- `train_model.py` : entraînement reproductible, sélection du meilleur modèle parmi Logistic Regression, Decision Tree et Random Forest, sauvegarde du pipeline.
- `app.py` : API Flask (`/api/predict`) et application Web.
- `templates/index.html`, `static/style.css` : interface utilisateur.
- `data/heart.csv` : emplacement du dataset.
- `models/heart_disease_model.joblib` : modèle généré après entraînement.
- `reports/` : rapport généré après entraînement.

## 1. Installation
Python 3.10 ou plus récent recommandé.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Dataset
Télécharger `heart.csv` depuis Kaggle :
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

Placer le fichier dans `data/heart.csv`.

Le script essaie aussi de télécharger automatiquement une copie publique du même fichier depuis GitHub si `data/heart.csv` est absent. Si le téléchargement automatique échoue, téléchargez le CSV depuis Kaggle et placez-le au chemin indiqué.

## 3. Entraîner et sauvegarder le modèle
```bash
python train_model.py
```
Le script :
- vérifie les colonnes attendues ;
- sépare train/test de façon stratifiée ;
- compare trois classifieurs avec les mêmes données de test ;
- choisit le meilleur F1-score ;
- sauvegarde le pipeline complet (prétraitement + modèle) dans `models/heart_disease_model.joblib` ;
- écrit les métriques et un rapport dans `reports/`.

## 4. Lancer l'application Web et l'API
```bash
python app.py
```
Ouvrir http://127.0.0.1:5000 dans le navigateur.

L'API :
- `GET /api/health` : état de disponibilité du modèle.
- `POST /api/predict` : reçoit les 11 variables explicatives en JSON et retourne classe prédite et probabilité estimée.

Exemple :
```bash
curl -X POST http://127.0.0.1:5000/api/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"Age\":45,\"Sex\":\"M\",\"ChestPainType\":\"ATA\",\"RestingBP\":130,\"Cholesterol\":230,\"FastingBS\":0,\"RestingECG\":\"Normal\",\"MaxHR\":150,\"ExerciseAngina\":\"N\",\"Oldpeak\":0.0,\"ST_Slope\":\"Up\"}"
```

## 5. Exécuter le notebook
Ouvrir `notebook.ipynb` dans Jupyter ou Google Colab. Le notebook cherche `data/heart.csv`, `heart.csv` ou télécharge le CSV public. Il peut également demander de téléverser le fichier.

## Important
Ce projet est pédagogique. Le modèle ne remplace pas un médecin, un examen clinique ou un diagnostic médical. Les prédictions ne doivent pas être utilisées pour prendre une décision médicale réelle.

## 6. Rapport et test API
Un modèle de rapport PDF est fourni dans `reports/Rapport_Mini_Projet.pdf`. Complétez le tableau de scores à partir des résultats réels générés dans `reports/model_comparison.csv` après entraînement.

Après avoir entraîné le modèle et lancé l'application (ou directement via le client de test Flask) :
```bash
python test_api.py
```
