#!/usr/bin/env python3
"""
Crée des données sur 10 jours pour tester le pipeline complet
"""
import json
from datetime import datetime, timedelta
import random

def create_test_data(days=10, sessions_per_day=15):
    """
    Crée des données réalistes sur X jours
    """
    data = []
    
    # Patterns réalistes
    patterns = {
        'weekday': {
            'co2_range': (0.0001, 0.0005),
            'sessions_range': (10, 20),
            'domains': ['chatgpt.com', 'github.com', 'stackoverflow.com', 'grok.com', 'google.com']
        },
        'weekend': {
            'co2_range': (0.0003, 0.0008),
            'sessions_range': (15, 25),
            'domains': ['youtube.com', 'netflix.com', 'twitter.com', 'reddit.com', 'chatgpt.com']
        }
    }
    
    # Date de début (il y a 10 jours)
    start_date = datetime.now() - timedelta(days=days)
    
    for day in range(days):
        current_date = start_date + timedelta(days=day)
        date_str = current_date.strftime('%Y-%m-%d')
        
        # Déterminer si weekend
        is_weekend = current_date.weekday() >= 5
        pattern = patterns['weekend' if is_weekend else 'weekday']
        
        # Nombre de sessions ce jour
        n_sessions = random.randint(pattern['sessions_range'][0], pattern['sessions_range'][1])
        
        for session in range(n_sessions):
            # CO2 aléatoire dans la plage
            co2 = random.uniform(*pattern['co2_range'])
            
            # Domaine aléatoire
            domain = random.choice(pattern['domains'])
            
            # Timestamps réalistes
            hour = random.randint(8, 23)  # Entre 8h et 23h
            minute = random.randint(0, 59)
            
            base_timestamp = int(current_date.replace(hour=hour, minute=minute).timestamp() * 1000)
            timestamps = [base_timestamp + i * 1000 for i in range(random.randint(3, 10))]
            
            # Taille et temps réalistes
            total_size = random.randint(1024, 10485760)  # 1KB à 10MB
            total_time = random.randint(30000, 300000)  # 30s à 5min
            
            session_data = {
                "co2Grams": co2,
                "date": date_str,
                "domain": domain,
                "timestamps": timestamps,
                "totalSize": total_size,
                "totalTime": total_time,
                "xhrRequests": random.randint(1, 10),
                "imagesRequests": random.randint(0, 15),
                "scriptRequests": random.randint(2, 12),
                "url": f"https://{domain}/page{session}",
                "fetchRequests": random.randint(0, 5),
                "mediaRequests": random.randint(0, 3),
                "webSocketRequests": random.randint(0, 2)
            }
            
            data.append(session_data)
    
    return data

# Créer et sauvegarder les données
print("🧪 Création de données de test (10 jours)...")
test_data = create_test_data(days=10)

print(f"✅ {len(test_data)} sessions créées")
print(f"📅 Du {(datetime.now() - timedelta(days=10)).strftime('%Y-%m-%d')} au {datetime.now().strftime('%Y-%m-%d')}")

# Sauvegarder dans un fichier
with open('test_data_10_days.json', 'w') as f:
    json.dump(test_data, f, indent=2)

print("💾 Données sauvegardées dans 'test_data_10_days.json'")

# Afficher un échantillon
print("\n📋 ÉCHANTILLON (3 premières sessions):")
for i, session in enumerate(test_data[:3]):
    print(f"\nSession {i+1}:")
    print(f"  Date: {session['date']}")
    print(f"  Domaine: {session['domain']}")
    print(f"  CO2: {session['co2Grams']:.8f} g")
    print(f"  Taille: {session['totalSize']} bytes")
    print(f"  Temps: {session['totalTime']} ms")