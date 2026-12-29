# Rapport du mini-projet — Heart Disease Prediction

> Ce rapport est un modèle à finaliser après l'exécution de `python train_model.py`. Les valeurs réelles sont automatiquement enregistrées dans `reports/summary.json` et `reports/model_comparison.csv`.

## 1. Introduction et objectif
L'objectif est de construire un système de classification supervisée capable d'estimer, à partir de variables démographiques et médicales, si la classe `HeartDisease` est 0 ou 1.

## 2. Description du jeu de données
Source : Fedesoriano, Heart Failure Prediction Dataset, Kaggle. Le dataset comporte 11 variables explicatives et une cible binaire `HeartDisease`. Les variables incluent âge, sexe, type de douleur thoracique, pression artérielle, cholestérol, glycémie à jeun, ECG au repos, fréquence cardiaque maximale, angine induite par l'effort, Oldpeak et pente ST.

## 3. Méthodologie et construction
Le dataset est nettoyé des doublons. Les valeurs nulles/suspectes de `RestingBP` et `Cholesterol` égales à zéro sont converties en valeurs manquantes, puis imputées dans un pipeline ajusté uniquement sur les données d'entraînement. Les variables catégorielles sont encodées par One-Hot Encoding et les variables numériques standardisées.

La séparation train/test est stratifiée (80 % / 20 %, `random_state=42`). Trois modèles sont comparés : régression logistique, arbre de décision et forêt aléatoire. Le meilleur est choisi selon le F1-score sur le test, en complément de la validation croisée.

## 4. Évaluation
Consulter `reports/model_comparison.csv`, `reports/summary.json` et `reports/classification_report.txt` après entraînement. Les métriques suivies sont Accuracy, Precision, Recall, F1-score et ROC-AUC. La matrice de confusion permet de distinguer les faux positifs et faux négatifs.

## 5. Déploiement
Le pipeline complet est sauvegardé avec Joblib. L'API Flask expose `GET /api/health` et `POST /api/predict`. L'application Web HTML/CSS/JavaScript transmet les 11 variables à l'API et affiche la classe prédite ainsi que la probabilité estimée.

## 6. Conclusion et limites
Ce système est un prototype pédagogique, entraîné sur un dataset public. Ses performances ne prouvent pas sa validité clinique. Une validation externe, l'analyse des biais, la calibration des probabilités et une évaluation par des professionnels seraient nécessaires avant tout usage réel. Le modèle ne remplace jamais un diagnostic médical.
