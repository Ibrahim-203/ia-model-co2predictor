"""
Module pour charger le modèle et faire des prédictions
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

class CO2Predictor:
    """Classe pour prédire les émissions CO2 et générer des recommandations"""
    
    def __init__(self, model_path='models/meilleur_modele_xgboost.pkl',
                 scaler_path='models/scaler.pkl',
                 features_path='models/features_info.pkl'):
        
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.load_model(model_path, scaler_path, features_path)
    
    def load_model(self, model_path, scaler_path, features_path):
        """
        Charge le modèle et les préprocesseurs
        """
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            features_info = joblib.load(features_path)
            self.feature_columns = features_info['features_columns']
            print(f"✅ Modèle chargé avec {len(self.feature_columns)} features")
        except Exception as e:
            print(f"❌ Erreur lors du chargement du modèle: {e}")
            raise
    
    def predict(self, X_features):
        """
        Fait une prédiction avec les features
        
        Args:
            X_features: DataFrame avec les features
            
        Returns:
            float: Prédiction de CO2 en grammes
        """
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
    
    def generate_recommendations(self, prediction, current_day_data, history_co2, threshold_percent=30):
        """
        Génère des recommandations personnalisées
        
        Args:
            prediction: CO2 prédit pour demain (g)
            current_day_data: Données du jour actuel (dict)
            history_co2: Liste des CO2 des jours précédents
            threshold_percent: Seuil pour les alertes (%)
            
        Returns:
            list: Liste de recommandations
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
        Génère un rapport complet de prédiction
        
        Returns:
            dict: Rapport structuré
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
                'confidence': 'medium'  # Pourrait être calculé à partir de l'incertitude du modèle
            }
        }
        
        return report