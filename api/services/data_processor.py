"""
Module pour traiter les données brutes de l'extension Chrome
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import sys

class DataProcessor:
    """Classe pour traiter et nettoyer les données de l'extension"""
    
    @staticmethod
    def load_raw_data(json_data):
        """
        Charge les données JSON brutes de l'extension
        
        Args:
            json_data: Données JSON brutes (liste de dictionnaires)
            
        Returns:
            DataFrame pandas nettoyé
        """
        # Convertir en DataFrame
        df = pd.DataFrame(json_data)
        
        # Convertir la date
        df['date'] = pd.to_datetime(df['date'])
        
        # Colonnes essentielles à garder
        essential_columns = [
            'date', 'domain', 'timestamps', 'totalSize', 'totalTime',
            'co2Grams', 'xhrRequests', 'imagesRequests', 'scriptRequests'
        ]
        
        # Garder seulement les colonnes existantes
        available_columns = [col for col in essential_columns if col in df.columns]
        df = df[available_columns]
        
        # Nettoyer les valeurs manquantes
        df = df.fillna(0)
        
        # Convertir les types
        numeric_columns = ['totalSize', 'totalTime', 'co2Grams', 
                          'xhrRequests', 'imagesRequests', 'scriptRequests']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        return df
    
    @staticmethod
    def create_session_features(df):
        """
        Crée des features au niveau session
        
        Args:
            df: DataFrame des sessions
            
        Returns:
            DataFrame avec features ajoutées
        """
        df_feat = df.copy()
        
        # Durée de session à partir des timestamps
        if 'timestamps' in df_feat.columns:
            df_feat['session_duration_sec'] = df_feat['timestamps'].apply(
                lambda x: (max(x) - min(x)) / 1000 if isinstance(x, list) and len(x) > 1 else 0
            )
        else:
            df_feat['session_duration_sec'] = df_feat['totalTime'] / 1000
        
        # Intensité des données (KB/sec)
        df_feat['data_intensity_kb_sec'] = df_feat['totalSize'] / df_feat['session_duration_sec'].replace(0, 1)
        
        # Total des requêtes
        request_columns = ['xhrRequests', 'imagesRequests', 'scriptRequests']
        existing_requests = [col for col in request_columns if col in df_feat.columns]
        df_feat['total_requests'] = df_feat[existing_requests].sum(axis=1)
        
        return df_feat
    
    @staticmethod
    def aggregate_by_day(df):
        """
        Agrège les données par jour
        
        Args:
            df: DataFrame des sessions avec features
            
        Returns:
            DataFrame journalier agrégé
        """
        # S'assurer que la colonne date existe
        if 'date' not in df.columns:
            raise ValueError("La colonne 'date' est requise")
        
        # Agrégation journalière
        daily_agg = {
            'total_co2_g': ('co2Grams', 'sum'),
            'total_size_mb': ('totalSize', lambda x: x.sum() / 1024),  # Convertir en MB
            'total_time_ms': ('totalTime', 'sum'),
            'total_duration_sec': ('session_duration_sec', 'sum'),
            'avg_data_intensity': ('data_intensity_kb_sec', 'mean'),
            'total_requests': ('total_requests', 'sum'),
            'unique_domains': ('domain', 'nunique')
        }
        
        # Créer l'agrégation avec seulement les colonnes disponibles
        agg_dict = {}
        for key, (col, func) in daily_agg.items():
            if col in df.columns:
                agg_dict[key] = (col, func)
        
        if not agg_dict:
            raise ValueError("Aucune colonne valide pour l'agrégation")
        
        # Grouper par jour
        daily_df = df.groupby(df['date'].dt.date).agg(**agg_dict).reset_index()
        daily_df['date'] = pd.to_datetime(daily_df['date'])
        
        # Ajouter les features temporelles
        daily_df['day_of_week'] = daily_df['date'].dt.dayofweek
        daily_df['is_weekend'] = (daily_df['day_of_week'] >= 5).astype(int)
        
        return daily_df
    
    @staticmethod
    def prepare_for_prediction(daily_df, historique_jours=7):
        """
        Prépare les données journalières pour la prédiction
        
        Args:
            daily_df: DataFrame journalier
            historique_jours: Nombre de jours d'historique à utiliser
            
        Returns:
            Tuple (X_features, historique_co2, dernier_jour)
        """
        if len(daily_df) < historique_jours + 1:
            raise ValueError(f"Besoin d'au moins {historique_jours + 1} jours de données")
        
        # Trier par date
        daily_df = daily_df.sort_values('date')
        
        # Créer les features temporelles
        df_temp = daily_df.copy()
        
        # Lags
        for lag in [1, 2, 7]:
            if len(df_temp) >= lag:
                df_temp[f'co2_lag_{lag}'] = df_temp['total_co2_g'].shift(lag)
        
        # Moyennes mobiles
        if len(df_temp) >= 3:
            df_temp['co2_ma_3'] = df_temp['total_co2_g'].rolling(3).mean().shift(1)
        
        if len(df_temp) >= 7:
            df_temp['co2_ma_7'] = df_temp['total_co2_g'].rolling(7).mean().shift(1)
        
        # Tendance
        if len(df_temp) >= 2:
            df_temp['co2_trend'] = df_temp['total_co2_g'].diff(1).shift(1)
        
        # Ratio d'intensité
        if 'avg_data_intensity' in df_temp.columns:
            rolling_mean_intensity = df_temp['avg_data_intensity'].rolling(7).mean().shift(1)
            df_temp['intensity_vs_avg'] = df_temp['avg_data_intensity'] / rolling_mean_intensity.replace(0, 1)
        
        # Supprimer les lignes avec valeurs manquantes
        df_temp = df_temp.dropna()
        
        if len(df_temp) == 0:
            raise ValueError("Pas assez de données après création des features temporelles")
        
        # Features pour la prédiction
        feature_columns = [
            'total_size_mb', 'total_time_ms', 'total_duration_sec',
            'avg_data_intensity', 'total_requests', 'unique_domains',
            'day_of_week', 'is_weekend', 'co2_lag_1', 'co2_lag_2',
            'co2_lag_7', 'co2_ma_3', 'co2_ma_7', 'co2_trend',
            'intensity_vs_avg'
        ]
        
        # Garder seulement les colonnes disponibles
        available_features = [col for col in feature_columns if col in df_temp.columns]
        
        # Dernier jour avec toutes les features
        dernier_ligne = df_temp.iloc[-1]
        X_prediction = dernier_ligne[available_features].to_frame().T
        
        # Historique des CO2
        historique_co2 = daily_df['total_co2_g'].tail(historique_jours).tolist()
        
        # Dernier jour complet
        dernier_jour_data = {
            'date': daily_df['date'].iloc[-1].date(),
            'total_co2_g': daily_df['total_co2_g'].iloc[-1],
            'total_size_mb': daily_df['total_size_mb'].iloc[-1],
            'total_time_ms': daily_df['total_time_ms'].iloc[-1],
            'total_duration_sec': daily_df['total_duration_sec'].iloc[-1],
            'avg_data_intensity': daily_df['avg_data_intensity'].iloc[-1] if 'avg_data_intensity' in daily_df.columns else 0,
            'total_requests': daily_df['total_requests'].iloc[-1],
            'unique_domains': daily_df['unique_domains'].iloc[-1],
            'day_of_week': daily_df['day_of_week'].iloc[-1],
            'is_weekend': daily_df['is_weekend'].iloc[-1]
        }
        
        return X_prediction, historique_co2, dernier_jour_data
    
    @staticmethod
    def process_raw_json_for_prediction(json_data):
        """
        Pipeline complet : des données brutes à la préparation pour prédiction
        
        Args:
            json_data: Données JSON brutes de l'extension
            
        Returns:
            Tuple (X_features, historique_co2, dernier_jour_data, stats)
        """
        # 1. Charger les données brutes
        df_raw = DataProcessor.load_raw_data(json_data)
        
        # 2. Créer les features de session
        df_with_features = DataProcessor.create_session_features(df_raw)
        
        # 3. Agrégation journalière
        daily_data = DataProcessor.aggregate_by_day(df_with_features)
        
        # 4. Statistiques
        stats = {
            'total_sessions': len(df_raw),
            'total_days': len(daily_data),
            'date_range': {
                'start': daily_data['date'].min().strftime('%Y-%m-%d'),
                'end': daily_data['date'].max().strftime('%Y-%m-%d')
            },
            'avg_co2_per_day': daily_data['total_co2_g'].mean(),
            'total_co2': daily_data['total_co2_g'].sum()
        }
        
        # 5. Préparer pour la prédiction
        try:
            X_pred, historique, dernier_jour = DataProcessor.prepare_for_prediction(daily_data)
            return X_pred, historique, dernier_jour, stats
        except ValueError as e:
            raise ValueError(f"Pas assez de données pour la prédiction: {str(e)}")
