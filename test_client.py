"""
Client de test pour l'API
"""
import requests
import json
import time

class APIClient:
    def __init__(self, base_url='http://localhost:5000'):
        self.base_url = base_url
    
    def health_check(self):
        """Vérifie que l'API est en ligne"""
        try:
            response = requests.get(f"{self.base_url}/api/health", timeout=5)
            return response.json()
        except requests.exceptions.ConnectionError:
            return {'error': 'API non disponible'}
    
    def simulate_prediction(self, input_data=None):
        """Teste l'endpoint de simulation"""
        payload = {'input_data': input_data} if input_data else {}
        response = requests.post(
            f"{self.base_url}/api/simulate-prediction",
            json=payload,
            headers={'Content-Type': 'application/json'}
        )
        return response.json()
    
    def predict_with_sample_data(self):
        """Teste avec des données d'exemple"""
        # Charger tes données réelles ou utiliser un échantillon
        sample_data = {
            "navigation_data": [
                {
                    "co2Grams": 0.00023,
                    "date": "2026-01-14",
                    "domain": "youtube.com",
                    "timestamps": [1736784000000, 1736784060000, 1736784120000],
                    "totalSize": 5242880,  # 5 MB
                    "totalTime": 120000,
                    "xhrRequests": 3,
                    "imagesRequests": 5,
                    "scriptRequests": 8
                },
                {
                    "co2Grams": 0.00015,
                    "date": "2026-01-14",
                    "domain": "github.com",
                    "timestamps": [1736785000000, 1736785060000],
                    "totalSize": 1048576,  # 1 MB
                    "totalTime": 60000,
                    "xhrRequests": 2,
                    "imagesRequests": 3,
                    "scriptRequests": 4
                }
            ]
        }
        
        response = requests.post(
            f"{self.base_url}/api/predict",
            json=sample_data,
            headers={'Content-Type': 'application/json'}
        )
        return response.json()

def main():
    """Fonction principale de test"""
    client = APIClient()
    
    print("🧪 Test de l'API CO2 Prediction")
    print("=" * 40)
    
    # Test 1: Vérifier la santé
    print("\n1. Vérification de la santé de l'API...")
    health = client.health_check()
    print(f"   Résultat: {health}")
    
    if 'error' in health:
        print("❌ API non disponible. Démarrez d'abord l'API avec: python run_api.py")
        return
    
    # Test 2: Simulation
    print("\n2. Test de simulation...")
    simulation = client.simulate_prediction()
    if simulation.get('success'):
        pred = simulation['data']['prediction']
        print(f"   ✅ Prédiction simulée: {pred:.4f} g")
        print(f"   Nombre de recommandations: {len(simulation['data']['recommendations'])}")
    else:
        print(f"   ❌ Erreur: {simulation.get('error', 'Unknown')}")
    
    # Test 3: Avec données d'exemple
    print("\n3. Test avec données d'exemple...")
    try:
        prediction = client.predict_with_sample_data()
        if prediction.get('success'):
            print(f"   ✅ Prédiction réussie!")
            print(f"   CO2 prédit: {prediction['data']['prediction']['value']:.4f} g")
        else:
            print(f"   ❌ Erreur: {prediction.get('error', 'Unknown')}")
    except Exception as e:
        print(f"   ⚠️  Erreur (normal si pas assez de données): {str(e)}")
    
    print("\n" + "=" * 40)
    print("📋 Résumé des endpoints:")
    print(f"   Health: GET {client.base_url}/api/health")
    print(f"   Predict: POST {client.base_url}/api/predict")
    print(f"   Simulate: POST {client.base_url}/api/simulate-prediction")
    print(f"   Batch: POST {client.base_url}/api/batch-process")

if __name__ == '__main__':
    main()