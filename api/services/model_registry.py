"""
Service pour gérer le registre des modèles
Sépare la logique métier des routes
"""
import json
import os
import joblib
import shutil
from datetime import datetime
from collections import Counter

class ModelRegistryService:
    """Service pour interagir avec le registre des modèles"""
    
    def __init__(self, registry_file='models/model_registry.json'):
        self.registry_file = registry_file
    
    def _load_registry(self):
        """Charge le registre"""
        if os.path.exists(self.registry_file):
            with open(self.registry_file, 'r') as f:
                return json.load(f)
        return {'versions': [], 'created_at': datetime.now().isoformat()}
    
    def _save_registry(self, registry):
        """Sauvegarde le registre"""
        registry['last_updated'] = datetime.now().isoformat()
        registry['total_versions'] = len(registry['versions'])
        with open(self.registry_file, 'w') as f:
            json.dump(registry, f, indent=2)
    
    def list_models(self):
        """Liste toutes les versions"""
        registry = self._load_registry()
        
        models_list = []
        for v in registry['versions']:
            models_list.append({
                'version': v['version'],
                'model': v['model'],
                'mae': v['mae'],
                'r2': v.get('r2'),
                'date': v['date'],
                'data_days': v.get('data_days', '?')
            })
        
        return models_list
    
    def get_model_details(self, version_id):
        """Détails d'une version spécifique"""
        registry = self._load_registry()
        
        # Trouver la version
        version = next(
            (v for v in registry['versions'] if v['version'] == version_id),
            None
        )
        
        if not version:
            return None
        
        # Charger les métadonnées complètes si disponibles
        if 'files' in version and 'metrics' in version['files']:
            metrics_file = version['files']['metrics']
            if os.path.exists(metrics_file):
                with open(metrics_file, 'r') as f:
                    version['detailed_metrics'] = json.load(f)
        
        return version
    
    def get_evolution_data(self):
        """Données pour graphique d'évolution"""
        registry = self._load_registry()
        
        return {
            'dates': [v['date'] for v in registry['versions']],
            'mae_values': [v['mae'] for v in registry['versions']],
            'models': [v['model'] for v in registry['versions']],
            'versions': [v['version'] for v in registry['versions']]
        }
    
    def get_statistics(self):
        """Statistiques globales"""
        registry = self._load_registry()
        versions = registry['versions']
        
        if not versions:
            return {'message': 'Aucune version disponible'}
        
        best = min(versions, key=lambda x: x['mae'])
        worst = max(versions, key=lambda x: x['mae'])
        
        first = versions[0]
        last = versions[-1]
        improvement = ((first['mae'] - last['mae']) / first['mae'] * 100) if first['mae'] else 0
        
        model_counts = Counter([v['model'] for v in versions])
        
        return {
            'total_versions': len(versions),
            'best_model': {
                'version': best['version'],
                'model': best['model'],
                'mae': best['mae'],
                'date': best['date']
            },
            'worst_model': {
                'version': worst['version'],
                'model': worst['model'],
                'mae': worst['mae'],
                'date': worst['date']
            },
            'improvement_since_first': f"{improvement:.1f}%",
            'model_distribution': dict(model_counts),
            'first_training': first['date'],
            'last_training': last['date'],
            'average_mae': sum(v['mae'] for v in versions) / len(versions)
        }
    
    def compare_versions(self, version_a, version_b):
        """Compare deux versions"""
        registry = self._load_registry()
        
        v_a = next((v for v in registry['versions'] if v['version'] == version_a), None)
        v_b = next((v for v in registry['versions'] if v['version'] == version_b), None)
        
        if not v_a or not v_b:
            return None
        
        diff_mae = v_a['mae'] - v_b['mae']
        diff_percent = (diff_mae / v_a['mae']) * 100 if v_a['mae'] else 0
        
        return {
            'version_a': v_a,
            'version_b': v_b,
            'differences': {
                'mae': {
                    'absolute': diff_mae,
                    'percent': diff_percent,
                    'better': 'A' if diff_mae < 0 else 'B' if diff_mae > 0 else 'equal'
                }
            }
        }
    
    def rollback_to_version(self, version_id, admin_token):
        """Revenir à une ancienne version"""
        # Vérifier le token (à implémenter selon ta logique d'auth)
        if admin_token != os.getenv('ADMIN_TOKEN', 'secret-token-change-me'):
            return {'success': False, 'error': 'Non autorisé'}
        
        registry = self._load_registry()
        
        target = next(
            (v for v in registry['versions'] if v['version'] == version_id),
            None
        )
        
        if not target:
            return {'success': False, 'error': 'Version non trouvée'}
        
        files = target.get('files', {})
        
        if not files.get('model') or not os.path.exists(files['model']):
            return {'success': False, 'error': 'Fichiers modèle introuvables'}
        
        # Backup de l'actuel
        if os.path.exists('models/current/model.pkl'):
            backup_version = datetime.now().strftime('v%Y%m%d_%H%M%S')
            os.makedirs(f'models/backup/{backup_version}', exist_ok=True)
            shutil.copy('models/current/model.pkl', f'models/backup/{backup_version}/model.pkl')
            shutil.copy('models/current/scaler.pkl', f'models/backup/{backup_version}/scaler.pkl')
        
        # Rollback
        shutil.copy(files['model'], 'models/current/model.pkl')
        shutil.copy(files['scaler'], 'models/current/scaler.pkl')
        
        # Mettre à jour la config
        config_path = 'models/current/config.json'
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            config['current_model'] = {
                'name': target['model'],
                'mae': target['mae'],
                'r2': target.get('r2'),
                'update_date': datetime.now().isoformat(),
                'version': version_id,
                'note': 'Rollback effectué'
            }
            
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
        
        return {
            'success': True,
            'message': f"Rollback vers {version_id} effectué",
            'model': target['model'],
            'mae': target['mae']
        }