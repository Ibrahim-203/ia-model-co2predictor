"""
Application Flask principale
Version mise à jour pour utiliser le système fluide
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
    # INITIALISATION DU PRÉDICTEUR (MISE À JOUR)
    # ============================================================================
    
    try:
        from .predictor import CO2Predictor
        
        print("\n" + "="*50)
        print("🔄 Initialisation du prédicteur...")
        print("="*50)
        
        # Utiliser les nouveaux chemins par défaut (système fluide)
        # Mais garder la possibilité de les surcharger avec des variables d'env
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
            fallback_to_old=True  # Utilise l'ancien modèle si nouveau non trouvé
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
    # ENREGISTREMENT DES ROUTES
    # ============================================================================
    
    from .routes import create_routes
    create_routes(app, app.predictor)
    
    # ============================================================================
    # ROUTE RACINE (MISE À JOUR)
    # ============================================================================
    
    @app.route('/')
    def index():
        """Page d'accueil de l'API"""
        
        # Récupérer les infos du modèle
        model_info = app.predictor.get_info() if hasattr(app.predictor, 'get_info') else {}
        
        return {
            'service': 'CO2 Prediction API',
            'version': '1.1.0',  # Version mise à jour
            'status': 'operational',
            'model': {
                'type': model_info.get('model_type', 'unknown'),
                'mae': model_info.get('mae', 'N/A'),
                'features': model_info.get('features_count', 0)
            },
            'endpoints': {
                'health': '/api/health',
                'model-info': '/api/model-info',  # NOUVEAU
                'predict': '/api/predict',
                'batch_process': '/api/batch-process',
                'simulate': '/api/simulate-prediction'
            },
            'documentation': 'Consultez /api/health pour plus d\'infos'
        }
    
    return app

# Pour l'exécution directe
if __name__ == '__main__':
    app = create_app()
    port = int(os.getenv('API_PORT', 5000))
    
    print("\n" + "="*60)
    print("🚀 API CO2 Prediction - SYSTÈME FLUIDE ACTIVÉ")
    print("="*60)
    print(f"📡 Port: {port}")
    print(f"🔗 URL: http://localhost:{port}")
    print(f"📚 Documentation: http://localhost:{port}/")
    print(f"🔍 Health check: http://localhost:{port}/api/health")
    print(f"🤖 Model info: http://localhost:{port}/api/model-info")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=port, debug=True)