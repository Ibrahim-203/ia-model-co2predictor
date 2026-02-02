"""
Application Flask principale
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
    
    # Initialiser le prédicteur
    try:
        from .predictor import CO2Predictor
        
        model_path = os.getenv('MODEL_PATH', 'models/meilleur_modele_xgboost.pkl')
        scaler_path = os.getenv('SCALER_PATH', 'models/scaler.pkl')
        features_path = os.getenv('FEATURES_PATH', 'models/features_info.pkl')
        
        predictor = CO2Predictor(model_path, scaler_path, features_path)
        app.predictor = predictor
        
        print(f"✅ Prédicteur initialisé avec succès")
        
    except Exception as e:
        print(f"❌ Erreur lors de l'initialisation du prédicteur: {e}")
        # Créer un prédicteur factice pour le développement
        class DummyPredictor:
            def predict(self, X):
                return 0.5
            def generate_recommendations(self, *args, **kwargs):
                return [{'title': 'Mode développement', 'message': 'Modèle non chargé'}]
        
        app.predictor = DummyPredictor()
        print("⚠️  Mode développement: prédicteur factice utilisé")
    
    # Importer et enregistrer les routes
    from .routes import create_routes
    create_routes(app, app.predictor)
    
    # Route racine
    @app.route('/')
    def index():
        return {
            'service': 'CO2 Prediction API',
            'version': '1.0.0',
            'endpoints': {
                'health': '/api/health',
                'predict': '/api/predict',
                'batch_process': '/api/batch-process',
                'simulate': '/api/simulate-prediction'
            }
        }
    
    return app

# Pour l'exécution directe
if __name__ == '__main__':
    app = create_app()
    port = int(os.getenv('API_PORT', 5000))
    
    print(f"\n{'='*50}")
    print(f"🚀 API CO2 Prediction démarrée")
    print(f"📡 Port: {port}")
    print(f"🔗 URL: http://localhost:{port}")
    print(f"📚 Documentation: http://localhost:{port}/")
    print(f"{'='*50}\n")
    
    app.run(host='0.0.0.0', port=port, debug=True)