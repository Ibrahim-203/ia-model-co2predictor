📁 STRUCTURE DU PROJET
=======================

api/                 → Ton API Flask
├── app.py          → Application principale
├── routes.py       → Routes API
├── predictor.py    → Prédicteur (à mettre à jour)
└── data_processor.py → Traitement des données

models/             → Modèles ML
├── current/        → Modèle actuel utilisé par l'API
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── features.json
│   └── config.json
├── registry/       → Historique des versions
└── archive/        → Anciens modèles archivés

scripts/            → Scripts utilitaires
└── smart_retrain.py → Ré-entraînement automatique

old_models/         → Backup de tes anciens modèles