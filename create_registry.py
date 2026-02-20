#!/usr/bin/env python3
"""
Crée model_registry.json à partir des fichiers existants
SANS MODIFIER AUCUN FICHIER EXISTANT
"""
import os
import json
import glob
from datetime import datetime

print("🔍 Scan du dossier models/registry/...")

# 1. Chercher tous les fichiers metrics.json
metrics_files = glob.glob('models/registry/*_metrics.json')

if not metrics_files:
    print("❌ Aucun fichier metrics.json trouvé")
    print("👉 As-tu déjà exécuté smart_retrain.py ?")
    exit(1)

print(f"✅ {len(metrics_files)} fichiers metrics trouvés")

# 2. Construire le registre
registry = {
    'versions': [],
    'created_at': datetime.now().isoformat(),
    'last_updated': datetime.now().isoformat(),
    'total_versions': len(metrics_files)
}

for metrics_file in metrics_files:
    try:
        # Ouvrir le fichier metrics
        with open(metrics_file, 'r') as f:
            data = json.load(f)
        
        # Extraire les infos importantes
        version_info = {
            'version': data.get('version', 'unknown'),
            'model': data.get('best_model', 'unknown'),
            'mae': data.get('metrics', {}).get('mae', 0),
            'r2': data.get('metrics', {}).get('r2', 0),
            'date': data.get('timestamp', '')[:10],  # Juste la date
            'file': metrics_file
        }
        
        registry['versions'].append(version_info)
        print(f"   📄 {version_info['version']}: {version_info['model']} (MAE={version_info['mae']})")
        
    except Exception as e:
        print(f"   ⚠️ Erreur avec {metrics_file}: {e}")

# Trier par date (du plus ancien au plus récent)
registry['versions'].sort(key=lambda x: x['date'])

# 3. Sauvegarder le registre
output_file = 'models/model_registry.json'

# Vérifier si le fichier existe déjà
if os.path.exists(output_file):
    print(f"\n⚠️  Le fichier {output_file} existe déjà")
    reponse = input("   Veux-tu le remplacer ? (oui/non): ")
    if reponse.lower() != 'oui':
        print("❌ Opération annulée")
        exit(0)

# Sauvegarder
with open(output_file, 'w') as f:
    json.dump(registry, f, indent=2)

print(f"\n✅ Registre créé: {output_file}")
print(f"📊 {len(registry['versions'])} versions enregistrées")

# 4. Afficher un résumé
print("\n📋 RÉSUMÉ DES VERSIONS:")
print("-" * 50)
for v in registry['versions']:
    print(f"   {v['date']} | {v['model']:20} | MAE={v['mae']:.4f}g")
print("-" * 50)

# Trouver le meilleur modèle
best = min(registry['versions'], key=lambda x: x['mae'])
print(f"\n🏆 MEILLEUR MODÈLE HISTORIQUE:")
print(f"   {best['date']} | {best['model']} | MAE={best['mae']:.4f}g")