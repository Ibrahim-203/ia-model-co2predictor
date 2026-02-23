"""
Centralise tous les blueprints
"""
from flask import Blueprint
from api.routes.main_routes import main_bp
from api.routes.model_routes import model_bp

def register_blueprints(app, predictor):
    """Enregistre tous les blueprints dans l'application"""
    
    # Initialiser les routes principales avec le predictor
    from .main_routes import init_routes
    main_bp_with_routes = init_routes(predictor)
    
    # Enregistrer les blueprints
    app.register_blueprint(main_bp_with_routes, url_prefix='/api')
    app.register_blueprint(model_bp, url_prefix='/api/models')
    
    return app