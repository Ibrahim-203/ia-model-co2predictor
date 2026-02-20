#!/usr/bin/env python3
"""
SYSTÈME FLUIDE AVEC TES ÉTAPES ORIGINALES
"""
import pandas as pd
import numpy as np
import json
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import shutil
# Modèles
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

# ============================================================================
# FONCTIONS DE GESTION DU REGISTRE
# ============================================================================

def load_registry(registry_file='models/model_registry.json'):
    """
    Charge le registre des versions
    """
    if os.path.exists(registry_file):
        with open(registry_file, 'r') as f:
            return json.load(f)
    else:
        return {
            'versions': [],
            'created_at': datetime.now().isoformat(),
            'last_updated': datetime.now().isoformat(),
            'total_versions': 0
        }

def save_registry(registry, registry_file='models/model_registry.json'):
    """
    Sauvegarde le registre
    """
    registry['last_updated'] = datetime.now().isoformat()
    registry['total_versions'] = len(registry['versions'])
    
    with open(registry_file, 'w') as f:
        json.dump(registry, f, indent=2)
    
    print(f"   ✅ Registre mis à jour: {registry_file}")

def is_duplicate_training(registry, current_metrics, threshold=0.001):
    """
    Vérifie si cet entraînement est un doublon du précédent
    """
    if len(registry['versions']) == 0:
        return False
    
    last_version = registry['versions'][-1]
    
    # Comparer avec la dernière version
    last_mae = last_version.get('mae')
    current_mae = current_metrics.get('mae')
    
    if last_mae is None or current_mae is None:
        return False
    
    # Si les performances sont identiques à 0.1% près
    if abs(last_mae - current_mae) < threshold:
        print(f"   ⚠️  Performances identiques à la version précédente")
        print(f"      Précédent: MAE={last_mae:.4f} g")
        print(f"      Actuel:    MAE={current_mae:.4f} g")
        return True
    
    return False

def get_registry_stats(registry):
    """
    Calcule des statistiques sur l'historique
    """
    if len(registry['versions']) == 0:
        return None
    
    versions = registry['versions']
    
    # Meilleur modèle de tous les temps
    best = min(versions, key=lambda x: x.get('mae', float('inf')))
    
    # Évolution
    first_mae = versions[0].get('mae', 0)
    last_mae = versions[-1].get('mae', 0)
    improvement = (first_mae - last_mae) / first_mae * 100 if first_mae > 0 else 0
    
    # Modèle le plus fréquent
    from collections import Counter
    model_counts = Counter([v.get('model') for v in versions])
    most_common = model_counts.most_common(1)[0] if model_counts else ('N/A', 0)
    
    return {
        'total_versions': len(versions),
        'best_model': {
            'version': best.get('version'),
            'model': best.get('model'),
            'mae': best.get('mae'),
            'date': best.get('date')
        },
        'improvement_since_first': f"{improvement:.1f}%",
        'most_frequent_model': f"{most_common[0]} ({most_common[1]} fois)",
        'first_training': versions[0].get('date'),
        'last_training': versions[-1].get('date')
    }

print("=" * 70)
print("🔄 SYSTÈME FLUIDE - AVEC TES FEATURES ORIGINALES")
print("=" * 70)

# ============================================================================
# 1. CHARGEMENT DES DONNÉES
# ============================================================================

print("\n1. 📥 CHARGEMENT DES DONNÉES")
data_file = './data/data-19-02.json'  # ← À ADAPTER

try:
    with open(data_file, 'r') as f:
        raw_data = json.load(f)

    df_raw = pd.DataFrame(raw_data)
    df_raw['date'] = pd.to_datetime(df_raw['date'])

    print(f"   ✅ {len(df_raw)} sessions")
    print(f"   ✅ {df_raw['date'].dt.date.nunique()} jours uniques")

except Exception as e:
    print(f"❌ Erreur: {e}")
    exit(1)

# ============================================================================
# 2. ÉTAPE 1: FEATURES DE SESSION (COMME DANS TON CODE)
# ============================================================================

print("\n2. 🔧 CRÉATION DES FEATURES DE SESSION")

def creer_features_session(df):
    """Crée des features au niveau session (TON CODE)"""
    df_feat = df.copy()

    # Durée de la session en secondes (à partir des timestamps)
    if 'timestamps' in df_feat.columns:
        df_feat['session_duration_sec'] = df_feat['timestamps'].apply(
            lambda x: (max(x) - min(x)) / 1000 if len(x) > 1 else 0
        )

    # Intensité de données (KB/sec)
    df_feat['data_intensity'] = df_feat['totalSize'] / df_feat['session_duration_sec'].replace(0, 1)

    # Total des requêtes
    request_cols = ['xhrRequests', 'imagesRequests', 'scriptRequests']
    available_requests = [col for col in request_cols if col in df_feat.columns]
    if available_requests:
        df_feat['total_requests'] = df_feat[available_requests].sum(axis=1)

    return df_feat

df_features = creer_features_session(df_raw)

print(f"   ✅ Features de session créées")
print(f"   📊 Colonnes ajoutées: {[c for c in df_features.columns if c not in df_raw.columns]}")

# ============================================================================
# 3. ÉTAPE 2: AGRÉGATION PAR JOUR (COMME DANS TON CODE)
# ============================================================================

print("\n3. 📊 AGRÉGATION PAR JOUR")

def agreger_par_jour(df):
    """Agrège les données au niveau journalier (TON CODE)"""
    daily_data = df.groupby(df['date'].dt.date).agg({
        'co2Grams': 'sum',
        'totalSize': 'sum',
        'totalTime': 'sum',
        'session_duration_sec': 'sum',
        'data_intensity': 'mean',
        'total_requests': 'sum',
        'domain': 'nunique'
    }).reset_index()

    # Renommer les colonnes
    daily_data.columns = [
        'date',
        'total_co2_g',
        'total_size_mb',
        'total_time_ms',
        'total_duration_sec',
        'avg_data_intensity',
        'total_requests',
        'unique_domains'
    ]

    # Convertir la date
    daily_data['date'] = pd.to_datetime(daily_data['date'])

    # Ajouter jour de semaine
    daily_data['day_of_week'] = daily_data['date'].dt.dayofweek
    daily_data['is_weekend'] = (daily_data['day_of_week'] >= 5).astype(int)

    return daily_data

daily_df = agreger_par_jour(df_features)

print(f"   ✅ {len(daily_df)} jours agrégés")
print(f"   📋 Colonnes: {daily_df.columns.tolist()}")
print(f"\n   📅 Aperçu des 3 premiers jours:")
print(daily_df.head(3).to_string())

# ============================================================================
# 4. ÉTAPE 3: FEATURES TEMPORELLES (COMME DANS TON CODE)
# ============================================================================

print("\n4. ⏱️ CRÉATION DES FEATURES TEMPORELLES")

def creer_features_temporelles(daily_df):
    """Crée des features basées sur l'historique (TON CODE)"""
    df_temp = daily_df.copy().sort_values('date')

    # 1. LAGS
    df_temp['co2_lag_1'] = df_temp['total_co2_g'].shift(1)
    df_temp['co2_lag_2'] = df_temp['total_co2_g'].shift(2)
    df_temp['co2_lag_7'] = df_temp['total_co2_g'].shift(7)

    # 2. MOYENNES MOBILES
    df_temp['co2_ma_3'] = df_temp['total_co2_g'].rolling(3).mean().shift(1)
    df_temp['co2_ma_7'] = df_temp['total_co2_g'].rolling(7).mean().shift(1)

    # 3. TENDANCES
    df_temp['co2_trend'] = df_temp['total_co2_g'].diff(1).shift(1)

    # 4. RATIOS
    df_temp['intensity_vs_avg'] = df_temp['avg_data_intensity'] / df_temp['avg_data_intensity'].rolling(7).mean().shift(1)

    return df_temp.dropna()

daily_features = creer_features_temporelles(daily_df)

print(f"   ✅ Features temporelles créées")
print(f"   📊 Nouvelles colonnes: {[c for c in daily_features.columns if c not in daily_df.columns]}")
print(f"\n   📅 Après lags: {len(daily_features)} jours exploitables")
print(f"   📈 Aperçu:")
print(daily_features[['date', 'total_co2_g', 'co2_lag_1', 'co2_ma_3', 'co2_trend']].head(3).to_string())

# ============================================================================
# 5. PRÉPARATION POUR LE ML
# ============================================================================

print("\n5. 🎯 PRÉPARATION POUR LE MACHINE LEARNING")

# Features pour le modèle (toutes les colonnes sauf date et target)
feature_cols = [col for col in daily_features.columns if col not in ['date', 'total_co2_g']]
X = daily_features[feature_cols]
y = daily_features['total_co2_g']

print(f"   ✅ {len(X)} échantillons disponibles")
print(f"   📊 {len(feature_cols)} features: {feature_cols}")

# ============================================================================
# 6. SPLIT TEMPOREL
# ============================================================================

print("\n6. 📊 SÉPARATION TRAIN/TEST")

train_size = int(len(X) * 0.8)
X_train = X.iloc[:train_size]
X_test = X.iloc[train_size:]
y_train = y.iloc[:train_size]
y_test = y.iloc[train_size:]

print(f"   • Entraînement: {len(X_train)} jours")
print(f"   • Test: {len(X_test)} jours")

# ============================================================================
# 7. NORMALISATION
# ============================================================================

print("\n7. ⚖️ NORMALISATION")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Garder les DataFrames avec noms de colonnes
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

print(f"   ✅ Scaler entraîné")

# ============================================================================
# 8. TEST DE TOUS LES MODÈLES
# ============================================================================

print("\n8. 🧠 TEST DE TOUS LES MODÈLES")

models_to_test = {
    'Régression Linéaire': LinearRegression(),
    'Ridge (L2)': Ridge(alpha=1.0),
    'Lasso (L1)': Lasso(alpha=0.1),
    'Arbre de Décision': DecisionTreeRegressor(max_depth=5, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
}

results = {}
trained_models = {}

print("\n   " + "-" * 60)
for name, model in models_to_test.items():
    try:
        # Entraînement
        model.fit(X_train_scaled, y_train)

        # Prédiction
        y_pred = model.predict(X_test_scaled)

        # Métriques
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Baseline (prédire la moyenne)
        baseline_pred = [y_train.mean()] * len(y_test)
        baseline_mae = mean_absolute_error(y_test, baseline_pred)

        results[name] = {
            'mae': mae,
            'r2': r2,
            'model': model
        }

        # Indicateur visuel de performance
        perf_indicator = "✅" if r2 > 0 else "⚠️" if r2 > -1 else "❌"

        print(f"   {name:20} MAE: {mae:8.4f} g  R²: {r2:8.3f}  {perf_indicator}")

    except Exception as e:
        print(f"   {name:20} ❌ Erreur: {str(e)[:30]}")

print("   " + "-" * 60)

# Afficher la baseline pour comparaison
print(f"\n   📊 BASELINE (moyenne): MAE = {baseline_mae:.4f} g")

# ============================================================================
# 9. TROUVER LE MEILLEUR MODÈLE
# ============================================================================

print("\n9. 🏆 SÉLECTION DU MEILLEUR MODÈLE")

# Filtrer les modèles avec R² > 0 (meilleurs que la baseline)
valid_models = {name: info for name, info in results.items() if info['r2'] > 0}

if valid_models:
    best_model_name = min(valid_models, key=lambda x: valid_models[x]['mae'])
    best_model_info = valid_models[best_model_name]
    best_model = best_model_info['model']

    print(f"\n   ✅ MEILLEUR MODÈLE: {best_model_name}")
    print(f"   📊 MAE: {best_model_info['mae']:.4f} g")
    print(f"   📈 R²: {best_model_info['r2']:.3f}")
    print(f"   🎯 Amélioration vs baseline: {(baseline_mae - best_model_info['mae']) / baseline_mae * 100:.1f}%")

else:
    print(f"\n   ⚠️  AUCUN MODÈLE N'EST MEILLEUR QUE LA BASELINE")
    print(f"   📊 Utilisation de la moyenne comme modèle par défaut")

    # Fallback: utiliser la moyenne
    best_model_name = "BASELINE (moyenne)"
    best_model_info = {'mae': baseline_mae, 'r2': 0}
    best_model = None

# ============================================================================
# SECTION 9.5 : PRÉPARATION DES INFORMATIONS (AVANT TOUTE SAUVEGARDE)
# ============================================================================

print("\n9.5 📋 PRÉPARATION DES INFORMATIONS")

# Version ID (provisoire)
temp_version_id = datetime.now().strftime('v%Y%m%d_%H%M%S')

# Préparer les métriques pour cette version
current_metrics = {
    'version': temp_version_id,
    'model': best_model_name,
    'mae': float(best_model_info['mae']) if best_model else None,
    'r2': float(best_model_info['r2']) if best_model else None,
    'date': datetime.now().strftime('%Y-%m-%d'),
    'timestamp': datetime.now().isoformat(),
    'data_days': len(daily_features),
    'data_info': {
        'total_sessions': len(df_raw),
        'total_days_initial': len(daily_df),
        'total_days_with_features': len(daily_features),
        'train_days': len(X_train),
        'test_days': len(X_test)
    }
}

print(f"   📊 Version proposée: {temp_version_id}")
print(f"   📈 Modèle: {best_model_name}")
print(f"   📉 MAE: {current_metrics['mae']:.4f} g")

# ============================================================================
# SECTION 9.6 : VÉRIFICATION DU REGISTRE (DÉCISION)
# ============================================================================

print("\n9.6 🔍 VÉRIFICATION DU REGISTRE")

# Charger le registre existant
registry_file = 'models/model_registry.json'
if os.path.exists(registry_file):
    with open(registry_file, 'r') as f:
        registry = json.load(f)
    print(f"   📂 Registre existant chargé ({len(registry['versions'])} versions)")
else:
    registry = {
        'versions': [],
        'created_at': datetime.now().isoformat(),
        'last_updated': datetime.now().isoformat()
    }
    print(f"   🆕 Création d'un nouveau registre")

# Fonction de détection des doublons
def is_duplicate_training(registry, current_metrics, threshold=0.001):
    """Vérifie si cet entraînement est un doublon du précédent"""
    if len(registry['versions']) == 0:
        return False
    
    last_version = registry['versions'][-1]
    
    # Comparer avec la dernière version
    last_mae = last_version.get('mae')
    current_mae = current_metrics.get('mae')
    
    if last_mae is None or current_mae is None:
        return False
    
    # Si les performances sont identiques à 0.1% près
    if abs(last_mae - current_mae) < threshold:
        print(f"\n   ⚠️  PERFORMANCES IDENTIQUES À LA VERSION PRÉCÉDENTE")
        print(f"      Précédent ({last_version['version']}): MAE={last_mae:.4f} g")
        print(f"      Actuel:                        MAE={current_mae:.4f} g")
        return True
    
    # Vérifier aussi si les données sont les mêmes (nombre de jours)
    last_days = last_version.get('data_days', 0)
    current_days = current_metrics.get('data_days', 0)
    
    if last_days == current_days and abs(last_mae - current_mae) < 0.01:
        print(f"\n   ⚠️  DONNÉES SIMILAIRES À LA VERSION PRÉCÉDENTE")
        print(f"      Même nombre de jours ({current_days}) et performances proches")
        return True
    
    return False

# Vérifier si c'est un doublon
is_duplicate = is_duplicate_training(registry, current_metrics)

if is_duplicate:
    print("\n   ❗ UN DOUBLON POTENTIEL A ÉTÉ DÉTECTÉ")
    print("   " + "-" * 50)
    print("   Que voulez-vous faire ?")
    print("   1. [recommandé] Annuler la sauvegarde (pas de nouveau modèle)")
    print("   2. Forcer la sauvegarde (créer une nouvelle version)")
    print("   3. Remplacer la dernière version (écraser)")
    print("   " + "-" * 50)
    
    choice = input("   Votre choix (1/2/3) [défaut=1]: ").strip()
    
    if choice == '2':
        print("   ✅ Sauvegarde forcée - création d'une nouvelle version")
        save_action = 'new'
    elif choice == '3':
        print("   ⚠️  Remplacement de la dernière version")
        save_action = 'replace'
    else:
        print("   ❌ Sauvegarde annulée - aucun fichier créé")
        print("\n" + "=" * 70)
        print("🏁 ENTRAÎNEMENT TERMINÉ - AUCUNE SAUVEGARDE EFFECTUÉE")
        print("=" * 70)
        exit(0)
else:
    save_action = 'new'
    print(f"   ✅ Nouvelle version détectée - sauvegarde autorisée")

# ============================================================================
# SECTION 10 : SAUVEGARDE COMPLÈTE (MAINTENANT QU'ON EST SÛR)
# ============================================================================

print("\n" + "=" * 70)
print("10. 💾 SAUVEGARDE DES FICHIERS")
print("=" * 70)

# Déterminer l'ID de version final
if save_action == 'replace' and len(registry['versions']) > 0:
    # Remplacer la dernière version
    version_id = registry['versions'][-1]['version']
    print(f"\n   📌 Remplacement de la version: {version_id}")
else:
    # Nouvelle version
    version_id = temp_version_id
    print(f"\n   🆕 Nouvelle version: {version_id}")

# Créer les dossiers si nécessaire
os.makedirs('models/registry', exist_ok=True)
os.makedirs('models/current', exist_ok=True)

# 10.1 Sauvegarder le MODÈLE (si existe)
print("\n   10.1 📦 Sauvegarde du modèle")
if best_model is not None:
    model_filename = f"models/registry/{version_id}_{best_model_name.replace(' ', '_')}.pkl"
    
    # Si on remplace, supprimer l'ancien fichier
    if save_action == 'replace':
        old_pattern = f"models/registry/{version_id}_*.pkl"
        import glob
        for old_file in glob.glob(old_pattern):
            if 'scaler' not in old_file:
                os.remove(old_file)
                print(f"       🗑️  Ancien modèle supprimé: {os.path.basename(old_file)}")
    
    joblib.dump(best_model, model_filename)
    print(f"       ✅ Modèle: {model_filename}")
    
    # Copier vers current (toujours fait)
    shutil.copy(model_filename, 'models/current/model.pkl')
    print(f"       ✅ Current mis à jour: models/current/model.pkl")
else:
    print(f"       ⚠️  Pas de modèle à sauvegarder")

# 10.2 Sauvegarder le SCALER
print("\n   10.2 ⚖️ Sauvegarde du scaler")
scaler_filename = f"models/registry/{version_id}_scaler.pkl"

if save_action == 'replace':
    old_scaler = f"models/registry/{version_id}_scaler.pkl"
    if os.path.exists(old_scaler):
        os.remove(old_scaler)
        print(f"       🗑️  Ancien scaler supprimé")

joblib.dump(scaler, scaler_filename)
shutil.copy(scaler_filename, 'models/current/scaler.pkl')
print(f"       ✅ Scaler: {scaler_filename}")
print(f"       ✅ Current mis à jour: models/current/scaler.pkl")

# 10.3 Sauvegarder les FEATURES
print("\n   10.3 📊 Sauvegarde des features")
features_info = {
    'features_columns': feature_cols,
    'n_features': len(feature_cols),
    'created_from': 'smart_retrain_complete_fixed',
    'version': version_id
}

features_filename = f"models/registry/{version_id}_features.json"

if save_action == 'replace':
    old_features = f"models/registry/{version_id}_features.json"
    if os.path.exists(old_features):
        os.remove(old_features)
        print(f"       🗑️  Ancien fichier features supprimé")

with open(features_filename, 'w') as f:
    json.dump(features_info, f, indent=2)

shutil.copy(features_filename, 'models/current/features.json')
print(f"       ✅ Features: {features_filename}")
print(f"       ✅ Current mis à jour: models/current/features.json")

# 10.4 Sauvegarder les MÉTADONNÉES
print("\n   10.4 📋 Sauvegarde des métadonnées")
metadata = {
    'version': version_id,
    'timestamp': datetime.now().isoformat(),
    'best_model': best_model_name,
    'metrics': {
        'mae': float(best_model_info['mae']) if best_model else None,
        'r2': float(best_model_info['r2']) if best_model else None,
        'baseline_mae': float(baseline_mae)
    },
    'data_info': {
        'total_sessions': len(df_raw),
        'total_days_initial': len(daily_df),
        'total_days_with_features': len(daily_features),
        'train_days': len(X_train),
        'test_days': len(X_test)
    },
    'features': feature_cols,
    'all_results': {
        name: {'mae': float(info['mae']), 'r2': float(info['r2'])}
        for name, info in results.items()
    }
}

metadata_filename = f"models/registry/{version_id}_metrics.json"

if save_action == 'replace':
    old_metrics = f"models/registry/{version_id}_metrics.json"
    if os.path.exists(old_metrics):
        os.remove(old_metrics)
        print(f"       🗑️  Anciennes métadonnées supprimées")

with open(metadata_filename, 'w') as f:
    json.dump(metadata, f, indent=2)

shutil.copy(metadata_filename, 'models/current/metadata.json')
print(f"       ✅ Métadonnées: {metadata_filename}")
print(f"       ✅ Current mis à jour: models/current/metadata.json")

# 10.5 Configuration pour l'API
print("\n   10.5 🔧 Configuration API")
api_config = {
    'current_model': {
        'name': best_model_name if best_model else 'BASELINE',
        'mae': float(best_model_info['mae']) if best_model else float(baseline_mae),
        'r2': float(best_model_info['r2']) if best_model else 0,
        'update_date': datetime.now().isoformat(),
        'version': version_id
    },
    'files': {
        'model': 'models/current/model.pkl' if best_model else None,
        'scaler': 'models/current/scaler.pkl',
        'features': 'models/current/features.json',
        'metadata': 'models/current/metadata.json'
    },
    'features': feature_cols,
    'baseline_mae': float(baseline_mae)
}

with open('models/current/config.json', 'w') as f:
    json.dump(api_config, f, indent=2)
print(f"       ✅ Config API: models/current/config.json")

# ============================================================================
# SECTION 10.6 : MISE À JOUR DU REGISTRE GLOBAL
# ============================================================================

print("\n   10.6 📚 Mise à jour du registre global")

# Mettre à jour les métriques avec les vrais chemins
current_metrics['version'] = version_id
current_metrics['files'] = {
    'model': model_filename if best_model else None,
    'scaler': scaler_filename,
    'features': features_filename,
    'metrics': metadata_filename
}

if save_action == 'replace':
    # Remplacer la dernière version
    registry['versions'][-1] = current_metrics
    print(f"       ✅ Version {version_id} remplacée dans le registre")
elif save_action == 'new':
    # Ajouter la nouvelle version
    registry['versions'].append(current_metrics)
    print(f"       ✅ Version {version_id} ajoutée au registre")

# Mettre à jour les métadonnées du registre
registry['last_updated'] = datetime.now().isoformat()
registry['total_versions'] = len(registry['versions'])

# Sauvegarder le registre
with open(registry_file, 'w') as f:
    json.dump(registry, f, indent=2)

print(f"       ✅ Registre sauvegardé: {registry_file}")

# Afficher des statistiques
if len(registry['versions']) > 1:
    prev_mae = registry['versions'][-2]['mae']
    curr_mae = current_metrics['mae']
    if prev_mae and curr_mae:
        improvement = (prev_mae - curr_mae) / prev_mae * 100
        if improvement > 0:
            print(f"\n       📈 Progression: +{improvement:.1f}% depuis dernière version")
        elif improvement < 0:
            print(f"\n       📉 Régression: {improvement:.1f}% depuis dernière version")
        else:
            print(f"\n       📊 Performances stables")

print("\n   " + "=" * 50)
print("   ✅ SECTION 10 TERMINÉE AVEC SUCCÈS")
print("   " + "=" * 50)
# ============================================================================
# 11. VISUALISATION
# ============================================================================

print("\n11. 📊 GÉNÉRATION DES GRAPHIQUES")

plt.figure(figsize=(15, 5))

# Graphique 1: Prédictions vs Réalité (si modèle existe)
plt.subplot(1, 3, 1)
if best_model:
    y_pred_best = best_model.predict(X_test_scaled)
    plt.scatter(y_test, y_pred_best, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Réel (g)')
    plt.ylabel('Prédit (g)')
    plt.title(f'Prédictions - {best_model_name}')
else:
    plt.text(0.5, 0.5, 'Pas de modèle', ha='center', va='center')
plt.grid(True, alpha=0.3)

# Graphique 2: Comparaison des MAE
plt.subplot(1, 3, 2)
model_names = list(results.keys())
model_maes = [results[n]['mae'] for n in model_names]
colors = ['green' if results[n]['r2'] > 0 else 'red' for n in model_names]
plt.barh(range(len(model_names)), model_maes, color=colors, tick_label=model_names)
plt.axvline(x=baseline_mae, color='blue', linestyle='--', label=f'Baseline: {baseline_mae:.2f}g')
plt.xlabel('MAE (g)')
plt.title('Comparaison des modèles')
plt.legend()

# Graphique 3: R² scores
plt.subplot(1, 3, 3)
model_r2 = [results[n]['r2'] for n in model_names]
colors = ['green' if r2 > 0 else 'red' for r2 in model_r2]
plt.barh(range(len(model_names)), model_r2, color=colors, tick_label=model_names)
plt.axvline(x=0, color='black', linestyle='-')
plt.xlabel('R²')
plt.title('Score R² (positif = mieux que moyenne)')

plt.tight_layout()
plt.savefig('models/current/analysis.png', dpi=150, bbox_inches='tight')
print(f"   ✅ Graphique: models/current/analysis.png")

# ============================================================================
# 12. RÉSUMÉ FINAL
# ============================================================================

print("\n" + "=" * 70)
print("🎉 ANALYSE TERMINÉE - VOICI LE RÉSULTAT")
print("=" * 70)

print(f"""
📊 RÉSUMÉ DES DONNÉES:
   • Sessions totales: {len(df_raw)}
   • Jours initiaux: {len(daily_df)}
   • Jours exploitables: {len(daily_features)}
   • Features utilisées: {len(feature_cols)}

🏆 CLASSEMENT DES MODÈLES:
""")

sorted_results = sorted(results.items(), key=lambda x: x[1]['mae'])
for rank, (name, info) in enumerate(sorted_results, 1):
    emoji = "✅" if info['r2'] > 0 else "⚠️" if info['r2'] > -1 else "❌"
    print(f"   {rank}. {emoji} {name:25} MAE: {info['mae']:8.4f} g  R²: {info['r2']:6.3f}")

print(f"""
📁 FICHIERS CRÉÉS:
   • Modèle: models/current/model.pkl ({'existe' if best_model else 'baseline uniquement'})
   • Scaler: models/current/scaler.pkl
   • Features: models/current/features.json
   • Config: models/current/config.json
   • Graphique: models/current/analysis.png
""")

# Ajouter les stats du registre
stats = get_registry_stats(registry)
if stats:
    print(f"""
📊 STATISTIQUES HISTORIQUES:
   • Versions totales: {stats['total_versions']}
   • Premier entraînement: {stats['first_training']}
   • Dernier entraînement: {stats['last_training']}
   • Progression globale: {stats['improvement_since_first']}
   • Modèle le plus fréquent: {stats['most_frequent_model']}

🏆 MEILLEUR MODÈLE HISTORIQUE:
   • Version: {stats['best_model']['version']}
   • Modèle: {stats['best_model']['model']}
   • MAE: {stats['best_model']['mae']:.4f} g
   • Date: {stats['best_model']['date']}
""")

print("=" * 70)