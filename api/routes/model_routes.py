"""
Routes pour la gestion des modèles et de l'historique
"""
from flask import Blueprint, request, jsonify
from api.services.model_registry import ModelRegistryService
import os

# Créer un blueprint pour les routes de modèles
model_bp = Blueprint('model', __name__, url_prefix='/api/models')
registry_service = ModelRegistryService()

@model_bp.route('/list', methods=['GET'])
def list_models():
    """Liste toutes les versions"""
    try:
        models = registry_service.list_models()
        return jsonify({'success': True, 'data': models}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@model_bp.route('/<version_id>', methods=['GET'])
def get_model(version_id):
    """Détails d'une version"""
    try:
        model = registry_service.get_model_details(version_id)
        if not model:
            return jsonify({'success': False, 'error': 'Version non trouvée'}), 404
        return jsonify({'success': True, 'data': model}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@model_bp.route('/evolution', methods=['GET'])
def evolution():
    """Données pour graphique d'évolution"""
    try:
        data = registry_service.get_evolution_data()
        return jsonify({'success': True, 'data': data}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@model_bp.route('/stats', methods=['GET'])
def stats():
    """Statistiques globales"""
    try:
        stats = registry_service.get_statistics()
        return jsonify({'success': True, 'data': stats}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@model_bp.route('/compare', methods=['POST'])
def compare():
    """Compare deux versions"""
    try:
        data = request.get_json()
        if not data or 'version_a' not in data or 'version_b' not in data:
            return jsonify({'error': 'version_a et version_b requis'}), 400
        
        result = registry_service.compare_versions(data['version_a'], data['version_b'])
        if not result:
            return jsonify({'error': 'Versions non trouvées'}), 404
        
        return jsonify({'success': True, 'data': result}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@model_bp.route('/rollback/<version_id>', methods=['POST'])
def rollback(version_id):
    """Revenir à une ancienne version"""
    try:
        admin_token = request.headers.get('X-Admin-Token', '')
        result = registry_service.rollback_to_version(version_id, admin_token)
        
        if not result['success']:
            return jsonify(result), 403 if 'Non autorisé' in result['error'] else 404
        
        return jsonify(result), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500