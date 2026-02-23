"""
Application Flask principale
Version mise à jour pour utiliser le système fluide et l'architecture modulaire
"""
from flask import Flask
from flask_cors import CORS
import os
from dotenv import load_dotenv

# Charger les variables d'environnement
load_dotenv()

def create_app():
    """Crée et configure l'application Flask"""
    
    # Initialiser Flask
    app = Flask(__name__)
    
    # Configurer CORS pour permettre les requêtes depuis ton app React
    CORS(app, resources={
        r"/api/*": {
            "origins": ["http://localhost:3000", "http://localhost:5173"],  # React dev servers
            "methods": ["GET", "POST", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"]
        }
    })
    
    # Configuration
    app.config['JSON_SORT_KEYS'] = False
    app.config['SECRET_KEY'] = os.getenv('FLASK_SECRET_KEY', 'dev-secret-key-change-in-production')
    
    # ============================================================================
    # INITIALISATION DU PRÉDICTEUR
    # ============================================================================
    
    try:
        # IMPORTANT: Utiliser le bon chemin d'import avec la nouvelle structure
        from api.services.predictor import CO2Predictor
        
        print("\n" + "="*50)
        print("🔄 Initialisation du prédicteur...")
        print("="*50)
        
        # Utiliser les nouveaux chemins par défaut (système fluide)
        model_path = os.getenv('MODEL_PATH', 'models/current/model.pkl')
        scaler_path = os.getenv('SCALER_PATH', 'models/current/scaler.pkl')
        config_path = os.getenv('CONFIG_PATH', 'models/current/config.json')
        
        print(f"📂 Chemins de recherche:")
        print(f"   • Modèle: {model_path}")
        print(f"   • Scaler: {scaler_path}")
        print(f"   • Config: {config_path}")
        
        # Initialiser le prédicteur avec fallback automatique
        predictor = CO2Predictor(
            model_path=model_path,
            scaler_path=scaler_path,
            config_path=config_path,
            fallback_to_old=True
        )
        
        app.predictor = predictor
        print(f"\n✅ Prédicteur initialisé avec succès")
        
        # Afficher les infos du modèle chargé
        if hasattr(predictor, 'get_info'):
            info = predictor.get_info()
            print(f"\n📊 MODÈLE ACTIF:")
            print(f"   • Type: {info.get('model_type', 'Inconnu')}")
            print(f"   • MAE: {info.get('mae', 'N/A')} g")
            print(f"   • R²: {info.get('r2', 'N/A')}")
            print(f"   • Features: {info.get('features_count', 0)}")
        
    except ImportError as e:
        print(f"\n❌ Erreur d'import: {e}")
        print("⚠️  Vérifie que les chemins d'import sont corrects")
        print("   Structure attendue: api/services/predictor.py")
        raise
        
    except Exception as e:
        print(f"\n❌ Erreur lors de l'initialisation du prédicteur: {e}")
        print("⚠️  Mode dégradé: utilisation d'un prédicteur factice")
        
        # Prédicteur factice pour le mode dégradé
        class DummyPredictor:
            def predict(self, X):
                return 0.5
            
            def generate_recommendations(self, *args, **kwargs):
                return [{
                    'type': 'warning',
                    'title': '⚠️ Mode dégradé',
                    'message': 'Modèle non disponible',
                    'action': 'Vérifiez les fichiers dans models/current/',
                    'priority': 'high'
                }]
            
            def get_info(self):
                return {
                    'model_type': 'DUMMY (mode dégradé)',
                    'mae': 'N/A',
                    'r2': 'N/A',
                    'features_count': 0
                }
        
        app.predictor = DummyPredictor()
    
    # ============================================================================
    # ENREGISTREMENT DES BLUEPRINTS (NOUVEAU)
    # ============================================================================
    
    try:
        from api.routes import register_blueprints
        app = register_blueprints(app, app.predictor)
        print("✅ Blueprints enregistrés avec succès")
    except Exception as e:
        print(f"❌ Erreur lors de l'enregistrement des blueprints: {e}")
        raise
    
    # ============================================================================
    # ROUTE RACINE
    # ============================================================================
    
    @app.route('/')
    def index():
        """Page d'accueil de l'API"""
        
        # Récupérer les infos du modèle
        model_info = app.predictor.get_info() if hasattr(app.predictor, 'get_info') else {}
        
        # Lister les endpoints disponibles
        endpoints = []
        for rule in app.url_map.iter_rules():
            if rule.endpoint != 'static':
                endpoints.append({
                    'url': str(rule),
                    'methods': list(rule.methods - {'HEAD', 'OPTIONS'})
                })
        
        return {
            'service': 'CO2 Prediction API',
            'version': '1.2.0',  # Version mise à jour
            'status': 'operational',
            'model': {
                'type': model_info.get('model_type', 'unknown'),
                'mae': model_info.get('mae', 'N/A'),
                'features': model_info.get('features_count', 0)
            },
            'endpoints': sorted(endpoints, key=lambda x: x['url']),
            'documentation': {
                'health': '/api/health',
                'model-info': '/api/model-info',
                'predict': '/api/predict',
                'batch': '/api/batch-process',
                'simulate': '/api/simulate-prediction',
                'models': '/api/models/list',
                'model-stats': '/api/models/stats',
                'model-evolution': '/api/models/evolution'
            }
        }
    
    return app

# Pour l'exécution directe
if __name__ == '__main__':
    app = create_app()
    port = int(os.getenv('API_PORT', 5000))
    
    print("\n" + "="*70)
    print("🚀 API CO2 Prediction - ARCHITECTURE MODULAIRE ACTIVÉE")
    print("="*70)
    print(f"📡 Port: {port}")
    print(f"🔗 URL: http://localhost:{port}")
    print(f"\n📚 ENDPOINTS DISPONIBLES:")
    print(f"   • Santé:        http://localhost:{port}/api/health")
    print(f"   • Infos modèle: http://localhost:{port}/api/model-info")
    print(f"   • Prédiction:   http://localhost:{port}/api/predict")
    print(f"   • Batch:        http://localhost:{port}/api/batch-process")
    print(f"   • Simulation:   http://localhost:{port}/api/simulate-prediction")
    print(f"   • Liste modèles: http://localhost:{port}/api/models/list")
    print(f"   • Stats:        http://localhost:{port}/api/models/stats")
    print(f"   • Évolution:    http://localhost:{port}/api/models/evolution")
    print("="*70 + "\n")
    
    app.run(host='0.0.0.0', port=port, debug=True)