"""
Module pour charger le modèle et faire des prédictions
Version améliorée avec support du nouveau système fluide
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import json
import os

class CO2Predictor:
    """Classe pour prédire les émissions CO2 et générer des recommandations"""
    
    def __init__(self, 
                 model_path='models/current/model.pkl',  # NOUVEAU chemin par défaut
                 scaler_path='models/current/scaler.pkl',
                 config_path='models/current/config.json',
                 fallback_to_old=True):  # NOUVEAU : fallback vers ancien
        
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.model_info = {}
        
        # Essayer de charger le nouveau système d'abord
        if not self._load_new_system(model_path, scaler_path, config_path) and fallback_to_old:
            print("⚠️  Nouveau système non trouvé, tentative avec ancien...")
            self._load_old_system()
    
    # ============================================================================
    # NOUVELLES MÉTHODES (pour le système fluide)
    # ============================================================================
    
    def _load_new_system(self, model_path, scaler_path, config_path):
        """
        Charge le nouveau système (Lasso, etc.) depuis models/current/
        """
        try:
            # 1. Vérifier que les fichiers existent
            if not os.path.exists(model_path):
                print(f"   ❌ Fichier modèle introuvable: {model_path}")
                return False
            
            if not os.path.exists(scaler_path):
                print(f"   ❌ Fichier scaler introuvable: {scaler_path}")
                return False
            
            # 2. Charger le modèle
            self.model = joblib.load(model_path)
            print(f"   ✅ Modèle chargé: {model_path}")
            
            # 3. Charger le scaler
            self.scaler = joblib.load(scaler_path)
            print(f"   ✅ Scaler chargé")
            
            # 4. Charger la configuration (si existe)
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                self.model_info = config.get('current_model', {})
                self.feature_columns = config.get('features', [])
                print(f"   ✅ Configuration chargée: {self.model_info.get('name', 'Inconnu')}")
            else:
                # Fallback: essayer de charger features.json
                features_path = config_path.replace('config.json', 'features.json')
                if os.path.exists(features_path):
                    with open(features_path, 'r') as f:
                        features_data = json.load(f)
                    self.feature_columns = features_data.get('features_columns', [])
                    print(f"   ✅ Features chargées depuis features.json")
            
            print(f"   📊 {len(self.feature_columns)} features disponibles")
            return True
            
        except Exception as e:
            print(f"   ❌ Erreur chargement nouveau système: {e}")
            return False
    
    def _load_old_system(self):
        """
        Charge l'ancien système (XGBoost) - TON CODE ORIGINAL
        """
        try:
            # Chemins possibles pour l'ancien modèle
            old_paths = [
                ('models/meilleur_modele_xgboost.pkl', 'models/scaler.pkl', 'models/features_info.pkl'),
                ('old_models/meilleur_modele_xgboost.pkl', 'old_models/scaler.pkl', 'old_models/features_info.pkl'),
                ('../models/meilleur_modele_xgboost.pkl', '../models/scaler.pkl', '../models/features_info.pkl')
            ]
            
            for model_path, scaler_path, features_path in old_paths:
                if os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(features_path):
                    print(f"   📂 Ancien modèle trouvé: {model_path}")
                    
                    # TON CODE ORIGINAL DE CHARGEMENT
                    self.model = joblib.load(model_path)
                    self.scaler = joblib.load(scaler_path)
                    features_info = joblib.load(features_path)
                    self.feature_columns = features_info['features_columns']
                    
                    self.model_info = {
                        'name': 'XGBoost (ancien)',
                        'mae': 0.134,
                        'r2': 0.871
                    }
                    
                    print(f"   ✅ Ancien modèle chargé avec {len(self.feature_columns)} features")
                    return True
            
            print("   ❌ Aucun ancien modèle trouvé")
            return False
            
        except Exception as e:
            print(f"   ❌ Erreur chargement ancien modèle: {e}")
            return False
    
    # ============================================================================
    # MÉTHODE PREDICT (MODIFIÉE POUR SUPPORTER LES DEUX SYSTÈMES)
    # ============================================================================
    
    def predict(self, X_features):
        """
        Fait une prédiction avec les features
        
        Args:
            X_features: DataFrame avec les features
            
        Returns:
            float: Prédiction de CO2 en grammes
        """
        if self.model is None:
            raise ValueError("❌ Aucun modèle chargé!")
        
        # TON CODE ORIGINAL, juste adapté
        # S'assurer que toutes les colonnes nécessaires sont présentes
        for col in self.feature_columns:
            if col not in X_features.columns:
                X_features[col] = 0
        
        # Réorganiser dans le bon ordre
        X_ordered = X_features[self.feature_columns]
        
        # Normaliser
        X_scaled = self.scaler.transform(X_ordered)
        
        # Prédire
        prediction = self.model.predict(X_scaled)[0]
        
        # Éviter les valeurs négatives
        return max(prediction, 0.000001)
    
    # ============================================================================
    # TES MÉTHODES ORIGINALES (INCHANGÉES)
    # ============================================================================
    
    def generate_recommendations(self, prediction, current_day_data, history_co2, threshold_percent=30):
        """
        Génère des recommandations personnalisées - TON CODE ORIGINAL
        """
        recommendations = []
        
        # Calculer la moyenne historique
        if len(history_co2) > 0:
            avg_history = np.mean(history_co2)
        else:
            avg_history = prediction
        
        # 1. Comparaison avec l'historique
        if avg_history > 0:
            percent_change = ((prediction - avg_history) / avg_history) * 100
            
            if percent_change > threshold_percent:
                recommendations.append({
                    'type': 'warning',
                    'title': '⚠️ Augmentation prévue',
                    'message': f'Prévision {percent_change:.0f}% au-dessus de votre moyenne',
                    'action': 'Évitez le streaming HD aujourd\'hui',
                    'priority': 'high'
                })
            elif percent_change < -threshold_percent:
                recommendations.append({
                    'type': 'positive',
                    'title': '✅ Diminution prévue',
                    'message': f'Prévision {abs(percent_change):.0f}% en dessous de votre moyenne',
                    'action': 'Continuez vos bonnes habitudes !',
                    'priority': 'low'
                })
        
        # 2. Analyse de l'intensité des données
        intensity = current_day_data.get('avg_data_intensity', 0)
        if intensity > 10000:  # Streaming probable
            recommendations.append({
                'type': 'suggestion',
                'title': '🎥 Streaming détecté',
                'message': f'Intensité élevée: {intensity:.0f} KB/s',
                'action': 'Passez en qualité 720p pour réduire de ~50%',
                'priority': 'medium'
            })
        
        # 3. Temps de navigation
        hours_today = current_day_data.get('total_time_ms', 0) / 3600000
        if hours_today > 4:
            recommendations.append({
                'type': 'suggestion',
                'title': '⏰ Temps élevé',
                'message': f'{hours_today:.1f} heures de navigation aujourd\'hui',
                'action': 'Planifiez des pauses numériques',
                'priority': 'medium'
            })
        
        # 4. Catégorisation de l'empreinte
        if prediction < 0.5:
            category = 'Très basse'
            emoji = '🌿'
            color = 'green'
        elif prediction < 1.0:
            category = 'Basse'
            emoji = '✅'
            color = 'lightgreen'
        elif prediction < 2.0:
            category = 'Moyenne'
            emoji = '⚠️'
            color = 'orange'
        else:
            category = 'Élevée'
            emoji = '🔴'
            color = 'red'
        
        recommendations.append({
            'type': 'info',
            'title': f'{emoji} Niveau: {category}',
            'message': f'Prévision: {prediction:.3f} g CO₂',
            'action': 'Consultez les recommandations ci-dessous',
            'priority': 'info',
            'color': color
        })
        
        # Trier par priorité
        priority_order = {'high': 0, 'medium': 1, 'low': 2, 'info': 3}
        recommendations.sort(key=lambda x: priority_order.get(x['priority'], 4))
        
        return recommendations
    
    def get_prediction_report(self, prediction, recommendations, current_day_data, history_co2):
        """
        Génère un rapport complet de prédiction - TON CODE ORIGINAL
        """
        # Calculer les statistiques
        if len(history_co2) > 0:
            avg_history = np.mean(history_co2)
            min_history = min(history_co2)
            max_history = max(history_co2)
        else:
            avg_history = prediction
            min_history = prediction
            max_history = prediction
        
        report = {
            'prediction': {
                'value': float(prediction),
                'unit': 'grams',
                'timestamp': pd.Timestamp.now().isoformat()
            },
            'current_day': current_day_data,
            'history': {
                'values': [float(x) for x in history_co2],
                'average': float(avg_history),
                'min': float(min_history),
                'max': float(max_history)
            },
            'comparison': {
                'vs_average': float(prediction - avg_history) if avg_history > 0 else 0,
                'vs_average_percent': float(((prediction - avg_history) / avg_history * 100) if avg_history > 0 else 0)
            },
            'recommendations': recommendations,
            'summary': {
                'category': 'low' if prediction < 1.0 else 'medium' if prediction < 2.0 else 'high',
                'trend': 'increasing' if prediction > avg_history else 'decreasing',
                'confidence': 'medium',
                'model_type': self.model_info.get('name', 'unknown')
            }
        }
        
        return report
    
    def get_info(self):
        """NOUVELLE MÉTHODE: retourne les infos sur le modèle actuel"""
        return {
            'model_type': self.model_info.get('name', 'Inconnu'),
            'mae': self.model_info.get('mae', 'N/A'),
            'r2': self.model_info.get('r2', 'N/A'),
            'features_count': len(self.feature_columns) if self.feature_columns else 0,
            'is_new_system': self.model_info.get('name') != 'XGBoost (ancien)'
        }