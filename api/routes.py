"""
Routes API pour l'application Flask
Version améliorée avec support du nouveau système
"""
from flask import Flask, request, jsonify
from .data_processor import DataProcessor
from .predictor import CO2Predictor
import traceback

import numpy as np
import pandas as pd
from datetime import datetime, date
import json

def convert_to_serializable(obj):
    """
    Convertit les types NumPy/pandas en types Python natifs
    """
    # 1. Si c'est un type NumPy
    if isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    
    # 2. Si c'est un pandas Series/DataFrame
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict('records')
    
    # 3. Si c'est un datetime
    elif isinstance(obj, (datetime, date)):
        return obj.isoformat()
    
    # 4. Si c'est un dictionnaire, convertir récursivement
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    
    # 5. Si c'est une liste/tuple, convertir chaque élément
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    
    # 6. Sinon, retourner tel quel
    else:
        return obj

def create_routes(app, predictor):
    """
    Crée les routes de l'API
    
    Args:
        app: Application Flask
        predictor: Instance de CO2Predictor
    """
    
    @app.route('/api/health', methods=['GET'])
    def health_check():
        """Endpoint de santé de l'API"""
        # Récupérer les infos du modèle
        model_info = predictor.get_info() if hasattr(predictor, 'get_info') else {'model_type': 'unknown'}
        
        return jsonify({
            'status': 'healthy',
            'service': 'CO2 Prediction API',
            'version': '1.0.0',
            'model': model_info.get('model_type', 'unknown'),
            'features_count': model_info.get('features_count', 0)
        })
    
    # ============================================================================
    # NOUVELLE ROUTE : Informations sur le modèle
    # ============================================================================
    
    @app.route('/api/model-info', methods=['GET'])
    def model_info():
        """
        Retourne les informations sur le modèle actuellement utilisé
        """
        try:
            if hasattr(predictor, 'get_info'):
                info = predictor.get_info()
            else:
                # Fallback pour l'ancien système
                info = {
                    'model_type': 'XGBoost (ancien)',
                    'features_count': len(predictor.feature_columns) if hasattr(predictor, 'feature_columns') else 0,
                    'note': 'Modèle original'
                }
            
            return jsonify({
                'success': True,
                'data': info
            }), 200
            
        except Exception as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500
    
    # ============================================================================
    # ROUTE PRINCIPALE DE PRÉDICTION (AMÉLIORÉE)
    # ============================================================================
    
    @app.route('/api/predict', methods=['POST'])
    def predict():
        """
        Endpoint principal pour faire des prédictions
        
        Attend un JSON avec les données de navigation
        """
        try:
            # Vérifier les données reçues
            if not request.is_json:
                return jsonify({
                    'error': 'Content-Type must be application/json'
                }), 400
            
            data = request.get_json()

            if not data or 'navigation_data' not in data:
                return jsonify({
                    'error': 'Missing "navigation_data" in request body'
                }), 400
            
            # Traiter les données brutes
            try:
                X_pred, history_co2, current_day, stats = DataProcessor.process_raw_json_for_prediction(
                    data['navigation_data']
                )
            except ValueError as e:
                return jsonify({
                    'error': str(e),
                    'code': 'INSUFFICIENT_DATA',
                    'required_days': 8,
                    'available_days': len(data['navigation_data'])
                }), 400
            
            # Faire la prédiction
            prediction = predictor.predict(X_pred)
            
            # Générer les recommandations
            recommendations = predictor.generate_recommendations(
                prediction, current_day, history_co2
            )
            
            # Générer le rapport complet
            report = predictor.get_prediction_report(
                prediction, recommendations, current_day, history_co2
            )
            
            # Ajouter les statistiques
            report['statistics'] = stats
            
            # ===============================================
            # AJOUT : Informations sur le modèle utilisé
            # ===============================================
            if hasattr(predictor, 'get_info'):
                report['model_info'] = predictor.get_info()
            else:
                report['model_info'] = {
                    'model_type': 'XGBoost (ancien)',
                    'note': 'Modèle original'
                }

            # ===============================================
            # CONVERSION CRITIQUE
            # ===============================================
            report_serializable = convert_to_serializable(report)
            
            return jsonify({
                'success': True,
                'data': report_serializable,
                'metadata': {
                    'prediction_time': datetime.now().isoformat(),
                    'api_version': '1.1'
                }
            }), 200
            
        except Exception as e:
            app.logger.error(f"Error in prediction: {str(e)}")
            app.logger.error(traceback.format_exc())
            
            return jsonify({
                'success': False,
                'error': 'Internal server error',
                'message': str(e)
            }), 500
    
    # ============================================================================
    # ROUTE BATCH PROCESS (INCHANGÉE)
    # ============================================================================
    
    @app.route('/api/batch-process', methods=['POST'])
    def batch_process():
        """
        Traite un batch de données et retourne les statistiques
        Sans faire de prédiction
        """
        try:
            if not request.is_json:
                return jsonify({'error': 'Content-Type must be application/json'}), 400
            
            data = request.get_json()
            
            if not data or 'navigation_data' not in data:
                return jsonify({'error': 'Missing navigation_data'}), 400
            
            # Traiter les données
            df_raw = DataProcessor.load_raw_data(data['navigation_data'])
            df_features = DataProcessor.create_session_features(df_raw)
            daily_data = DataProcessor.aggregate_by_day(df_features)
            
            # Calculer les statistiques détaillées
            stats = {
                'overview': {
                    'total_sessions': int(len(df_raw)),
                    'total_days': int(len(daily_data)),
                    'date_range': {
                        'start': daily_data['date'].min().strftime('%Y-%m-%d'),
                        'end': daily_data['date'].max().strftime('%Y-%m-%d')
                    }
                },
                'co2_stats': {
                    'total': float(daily_data['total_co2_g'].sum()),
                    'average_per_day': float(daily_data['total_co2_g'].mean()),
                    'min': float(daily_data['total_co2_g'].min()),
                    'max': float(daily_data['total_co2_g'].max())
                },
                'time_stats': {
                    'total_hours': float(daily_data['total_time_ms'].sum() / 3600000),
                    'average_hours_per_day': float(daily_data['total_time_ms'].mean() / 3600000)
                },
                'data_stats': {
                    'total_mb': float(daily_data['total_size_mb'].sum()),
                    'average_mb_per_day': float(daily_data['total_size_mb'].mean())
                },
                'last_7_days': {
                    'co2': daily_data['total_co2_g'].tail(7).tolist(),
                    'dates': daily_data['date'].tail(7).dt.strftime('%Y-%m-%d').tolist()
                }
            }
            
            return jsonify({
                'success': True,
                'data': stats
            }), 200
            
        except Exception as e:
            app.logger.error(f"Error in batch process: {str(e)}")
            return jsonify({'error': str(e)}), 500
    
    # ============================================================================
    # ROUTE SIMULATION (AMÉLIORÉE)
    # ============================================================================
    
    @app.route('/api/simulate-prediction', methods=['POST'])
    def simulate_prediction():
        """
        Simule une prédiction avec des données d'entrée manuelles
        Utile pour tester sans avoir de vraies données
        """
        try:
            data = request.get_json() or {}
            
            # Données par défaut pour la simulation
            default_data = {
                'total_size_mb': 150,
                'total_time_ms': 7200000,
                'total_duration_sec': 7200,
                'avg_data_intensity': 20800,
                'total_requests': 450,
                'unique_domains': 12,
                'day_of_week': 2,
                'is_weekend': 0,
                'co2_lag_1': 0.85,
                'co2_lag_2': 0.92,
                'co2_lag_7': 1.08,
                'co2_ma_3': 0.97,
                'co2_ma_7': 0.95,
                'co2_trend': 0.05,
                'intensity_vs_avg': 1.2
            }
            
            # Fusionner avec les données fournies
            input_data = {**default_data, **(data.get('input_data', {}))}
            
            # Créer un DataFrame
            import pandas as pd
            X_sim = pd.DataFrame([input_data])
            
            # S'assurer d'avoir toutes les colonnes
            if hasattr(predictor, 'feature_columns'):
                for col in predictor.feature_columns:
                    if col not in X_sim.columns:
                        X_sim[col] = 0
                
                X_ordered = X_sim[predictor.feature_columns]
            else:
                X_ordered = X_sim
            
            # Faire la prédiction
            prediction = predictor.predict(X_ordered)
            
            # Générer des recommandations simulées
            current_day_sim = {
                'total_size_mb': input_data['total_size_mb'],
                'total_time_ms': input_data['total_time_ms'],
                'avg_data_intensity': input_data['avg_data_intensity'],
                'day_of_week': input_data['day_of_week']
            }
            
            history_sim = [0.85, 0.92, 1.15, 0.78, 1.23, 0.95, 1.08]
            recommendations = predictor.generate_recommendations(
                prediction, current_day_sim, history_sim
            )
            
            # Ajouter les infos du modèle
            model_info = predictor.get_info() if hasattr(predictor, 'get_info') else {'model_type': 'unknown'}
            
            return jsonify({
                'success': True,
                'data': {
                    'prediction': float(prediction),
                    'recommendations': recommendations,
                    'input_used': input_data,
                    'model_info': model_info
                }
            }), 200
            
        except Exception as e:
            app.logger.error(f"Error in simulation: {str(e)}")
            return jsonify({'error': str(e)}), 500