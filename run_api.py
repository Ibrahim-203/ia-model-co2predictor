#!/usr/bin/env python3
"""
Script pour démarrer l'API
"""
import sys
import os

# Ajouter le dossier api au path
sys.path.append(os.path.join(os.path.dirname(__file__), 'api'))

from api.app import create_app

if __name__ == '__main__':
    app = create_app()
    port = int(os.getenv('API_PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)