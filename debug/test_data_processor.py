#!/usr/bin/env python3
"""
Test du DataProcessor ORIGINAL avec 10 jours de données
"""
import sys
import os
import json

sys.path.append(os.path.join(os.path.dirname(__file__), 'api'))

print("=" * 70)
print("🧪 TEST DATA_PROCESSOR ORIGINAL (version 8+ jours requise)")
print("=" * 70)

# Charger les données de test
try:
    with open('../test_data_10_days.json', 'r') as f:
        test_data = json.load(f)
    
    print(f"✅ Données chargées: {len(test_data)} sessions")
    
except FileNotFoundError:
    print("❌ Fichier test_data_10_days.json non trouvé")
    print("👉 Exécute d'abord: python create_10_days_data.py")
    sys.exit(1)

# Test 1: Importer le DataProcessor original
print("\n1. 📦 IMPORT DU MODULE ORIGINAL...")
try:
    # Essayer d'importer la version originale
    from data_processor import DataProcessor
    print("✅ DataProcessor original importé")
    
    # Vérifier les méthodes disponibles
    methods = [m for m in dir(DataProcessor) if not m.startswith('_')]
    print(f"   Méthodes disponibles: {methods}")
    
except ImportError as e:
    print(f"❌ Erreur import: {e}")
    print("\n🔧 Création d'une version fidèle de l'original...")
    
    import pandas as pd
    import numpy as np
    
    class DataProcessor:
        """Version fidèle du DataProcessor original"""
        
        @staticmethod
        def load_raw_data(json_data):
            print(f"   📥 load_raw_data: {len(json_data)} sessions")
            df = pd.DataFrame(json_data)
            
            # Nettoyage
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df = df.dropna(subset=['date'])
            
            # Conversion numérique
            numeric_cols = ['co2Grams', 'totalSize', 'totalTime', 
                          'xhrRequests', 'imagesRequests', 'scriptRequests']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            
            return df
        
        @staticmethod
        def create_session_features(df):
            print(f"   🔧 create_session_features")
            df_feat = df.copy()
            
            # Durée depuis timestamps
            if 'timestamps' in df_feat.columns:
                df_feat['session_duration_sec'] = df_feat['timestamps'].apply(
                    lambda x: (max(x) - min(x)) / 1000 if isinstance(x, list) and len(x) > 1 else 0
                )
            elif 'totalTime' in df_feat.columns:
                df_feat['session_duration_sec'] = df_feat['totalTime'] / 1000
            
            # Éviter division par 0
            df_feat['session_duration_sec'] = df_feat['session_duration_sec'].replace(0, 1)
            
            # Intensité
            if 'totalSize' in df_feat.columns:
                df_feat['data_intensity_kb_sec'] = df_feat['totalSize'] / df_feat['session_duration_sec']
            
            # Requêtes totales
            request_cols = ['xhrRequests', 'imagesRequests', 'scriptRequests']
            available = [c for c in request_cols if c in df_feat.columns]
            if available:
                df_feat['total_requests'] = df_feat[available].sum(axis=1)
            
            return df_feat
        
        @staticmethod
        def aggregate_by_day(df):
            print(f"   📊 aggregate_by_day")
            
            # Agrégation de base
            agg_dict = {
                'total_co2_g': ('co2Grams', 'sum'),
                'total_size_mb': ('totalSize', lambda x: x.sum() / 1024),
                'total_time_ms': ('totalTime', 'sum'),
                'total_requests': ('total_requests', 'sum'),
                'unique_domains': ('domain', 'nunique')
            }
            
            # Filtrer les colonnes disponibles
            available_agg = {}
            for key, (col, func) in agg_dict.items():
                if col in df.columns:
                    available_agg[key] = (col, func)
            
            daily = df.groupby(df['date'].dt.date).agg(**available_agg).reset_index()
            daily['date'] = pd.to_datetime(daily['date'])
            
            # Ajouter durée totale
            if 'session_duration_sec' in df.columns:
                daily['total_duration_sec'] = df.groupby(df['date'].dt.date)['session_duration_sec'].sum().values
            
            # Intensité moyenne
            if 'data_intensity_kb_sec' in df.columns:
                daily['avg_data_intensity'] = df.groupby(df['date'].dt.date)['data_intensity_kb_sec'].mean().values
            
            # Features temporelles
            daily['day_of_week'] = daily['date'].dt.dayofweek
            daily['is_weekend'] = (daily['day_of_week'] >= 5).astype(int)
            
            return daily
        
        @staticmethod
        def prepare_for_prediction(daily_df, historique_jours=7):
            print(f"   🎯 prepare_for_prediction (historique_jours={historique_jours})")
            
            # VÉRIFICATION CRITIQUE - C'EST ICI QUE ÇA CASSAIT !
            if len(daily_df) < historique_jours + 1:
                raise ValueError(f"Besoin d'au moins {historique_jours + 1} jours de données")
            
            # Trier par date
            daily_df = daily_df.sort_values('date')
            
            # Créer toutes les features originales
            # LAGS
            for lag in [1, 2, 7]:
                daily_df[f'co2_lag_{lag}'] = daily_df['total_co2_g'].shift(lag)
            
            # MOYENNES MOBILES
            daily_df['co2_ma_3'] = daily_df['total_co2_g'].rolling(3).mean().shift(1)
            daily_df['co2_ma_7'] = daily_df['total_co2_g'].rolling(7).mean().shift(1)
            
            # TENDANCE
            daily_df['co2_trend'] = daily_df['total_co2_g'].diff(1).shift(1)
            
            # RATIO INTENSITÉ
            if 'avg_data_intensity' in daily_df.columns:
                rolling_mean = daily_df['avg_data_intensity'].rolling(7).mean().shift(1)
                daily_df['intensity_vs_avg'] = daily_df['avg_data_intensity'] / rolling_mean.replace(0, 1)
            
            # Supprimer NaN
            daily_df = daily_df.dropna()
            
            # Features finales
            feature_columns = [
                'total_size_mb', 'total_time_ms', 'total_duration_sec',
                'avg_data_intensity', 'total_requests', 'unique_domains',
                'day_of_week', 'is_weekend',
                'co2_lag_1', 'co2_lag_2', 'co2_lag_7',
                'co2_ma_3', 'co2_ma_7', 'co2_trend',
                'intensity_vs_avg'
            ]
            
            # Garder seulement les colonnes disponibles
            available_features = [col for col in feature_columns if col in daily_df.columns]
            
            # Dernière ligne
            last_row = daily_df.iloc[-1]
            X_prediction = last_row[available_features].to_frame().T
            
            # Historique
            historique_co2 = daily_df['total_co2_g'].tail(historique_jours).tolist()
            
            # Dernier jour
            dernier_jour_data = {
                'date': daily_df['date'].iloc[-1].date(),
                'total_co2_g': daily_df['total_co2_g'].iloc[-1],
                'total_size_mb': daily_df['total_size_mb'].iloc[-1] if 'total_size_mb' in daily_df.columns else 0,
                'total_time_ms': daily_df['total_time_ms'].iloc[-1] if 'total_time_ms' in daily_df.columns else 0,
                'avg_data_intensity': daily_df['avg_data_intensity'].iloc[-1] if 'avg_data_intensity' in daily_df.columns else 0,
                'day_of_week': daily_df['day_of_week'].iloc[-1],
                'is_weekend': daily_df['is_weekend'].iloc[-1]
            }
            
            return X_prediction, historique_co2, dernier_jour_data

# Test 2: Exécuter le pipeline complet
print("\n2. 🚀 EXÉCUTION DU PIPELINE COMPLET...")
try:
    processor = DataProcessor()
    
    # Étape 1: Chargement
    print("\n   ÉTAPE 1: Chargement des données")
    df = processor.load_raw_data(test_data)
    print(f"      ✅ DataFrame: {df.shape}")
    print(f"      📅 Période: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"      📊 Jours uniques: {df['date'].dt.date.nunique()}")
    
    # Étape 2: Features de session
    print("\n   ÉTAPE 2: Features de session")
    df_features = processor.create_session_features(df)
    print(f"      ✅ Colonnes ajoutées: {[c for c in df_features.columns if c not in df.columns]}")
    
    # Étape 3: Agrégation journalière
    print("\n   ÉTAPE 3: Agrégation journalière")
    daily_df = processor.aggregate_by_day(df_features)
    print(f"      ✅ Jours agrégés: {len(daily_df)}")
    print(f"      📋 Colonnes daily: {list(daily_df.columns)}")
    
    # Étape 4: Préparation pour prédiction (LA PLUS IMPORTANTE)
    print("\n   ÉTAPE 4: Préparation pour prédiction")
    print(f"      📊 Jours disponibles: {len(daily_df)}")
    print(f"      📈 Besoin minimum: 8 jours (7 historique + 1)")
    
    try:
        X_pred, historique, dernier_jour = processor.prepare_for_prediction(daily_df, historique_jours=7)
        
        print(f"\n      🎉 SUCCÈS ! Pipeline complet exécuté")
        print(f"      ✅ X_pred shape: {X_pred.shape}")
        print(f"      ✅ Historique: {len(historique)} valeurs")
        print(f"      ✅ Dernier jour: {dernier_jour['date']}")
        
        print(f"\n      📊 FEATURES CRÉÉES:")
        for col in X_pred.columns:
            print(f"      • {col}: {X_pred[col].iloc[0]}")
        
        print(f"\n      📈 HISTORIQUE CO2 (7 derniers jours):")
        for i, co2 in enumerate(historique):
            print(f"      J-{len(historique)-i}: {co2:.6f} g")
        
        # Vérifier qu'on a bien 8+ jours
        jours_needed = 8
        jours_available = len(daily_df)
        
        if jours_available >= jours_needed:
            print(f"\n      ✅ CONDITION SATISFAITE: {jours_available} ≥ {jours_needed} jours")
        else:
            print(f"\n      ❌ CONDITION NON SATISFAITE: {jours_available} < {jours_needed} jours")
        
    except ValueError as e:
        print(f"\n      ❌ ERREUR dans prepare_for_prediction: {e}")
        print(f"\n      🔍 ANALYSE DU PROBLÈME:")
        print(f"      • Jours dans daily_df: {len(daily_df)}")
        print(f"      • Jours nécessaires: 8 (7 historique + 1)")
        print(f"      • Différence: {len(daily_df) - 8}")
        
        # Vérifier pourquoi on n'a pas assez de jours
        if len(daily_df) < 8:
            print(f"\n      🕵️‍♂️ DIAGNOSTIC:")
            print(f"      1. Sessions totales: {len(test_data)}")
            print(f"      2. Jours uniques dans données brutes: {df['date'].dt.date.nunique()}")
            print(f"      3. Jours après agrégation: {len(daily_df)}")
            
            # Vérifier les dates
            dates_uniques = df['date'].dt.date.unique()
            print(f"\n      4. Dates uniques trouvées ({len(dates_uniques)}):")
            for date in sorted(dates_uniques):
                sessions_ce_jour = len(df[df['date'].dt.date == date])
                print(f"         • {date}: {sessions_ce_jour} sessions")
    
    except Exception as e:
        print(f"\n      ❌ AUTRE ERREUR: {e}")
        import traceback
        traceback.print_exc()
    
except Exception as e:
    print(f"\n❌ ERREUR GLOBALE: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("📋 RÉSUMÉ DU TEST")
print("=" * 70)

# Calculer les statistiques
import pandas as pd
df_test = pd.DataFrame(test_data)
df_test['date'] = pd.to_datetime(df_test['date'])

print(f"\n📊 STATISTIQUES DES DONNÉES DE TEST:")
print(f"   • Sessions totales: {len(test_data)}")
print(f"   • Jours uniques: {df_test['date'].dt.date.nunique()}")
print(f"   • Période: {df_test['date'].min().date()} → {df_test['date'].max().date()}")
print(f"   • CO2 total: {df_test['co2Grams'].sum():.6f} g")
print(f"   • CO2 moyen par session: {df_test['co2Grams'].mean():.8f} g")

# Vérifier le nombre de jours
jours_uniques = df_test['date'].dt.date.nunique()
if jours_uniques >= 8:
    print(f"\n✅ TES DONNÉES SATISFONT LA CONDITION: {jours_uniques} ≥ 8 jours")
    print("   Le pipeline original DEVRAIT fonctionner")
else:
    print(f"\n❌ TES DONNÉES NE SATISFONT PAS LA CONDITION: {jours_uniques} < 8 jours")
    print("   Le pipeline original va échouer")
    print(f"\n💡 SOLUTION: Augmentez 'days' dans create_10_days_data.py")