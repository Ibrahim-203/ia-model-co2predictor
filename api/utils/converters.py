import numpy as np
import pandas as pd
from datetime import datetime, date
import json

def convert_to_serializable(obj):
    """
    Convertit les types NumPy/pandas en types Python natifs
    """
    # 1. Si c'est un type NumPy
    if isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    
    # 2. Si c'est un pandas Series/DataFrame
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict('records')
    
    # 3. Si c'est un datetime
    elif isinstance(obj, (datetime, date)):
        return obj.isoformat()
    
    # 4. Si c'est un dictionnaire, convertir récursivement
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    
    # 5. Si c'est une liste/tuple, convertir chaque élément
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    
    # 6. Sinon, retourner tel quel
    else:
        return obj
