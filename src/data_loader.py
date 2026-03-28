# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 17:11:26 2026

@author: flyro
"""

import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

def load_raw_data(filename="bank-full.csv"):
    """Carga datos crudos desde CSV"""
    file_path = RAW_DATA_DIR / filename
    print(f" Cargando datos desde: {file_path}")
    return pd.read_csv(file_path, sep=';')

def save_processed_data(df, filename="processed_data.csv"):
    """Guarda datos procesados en CSV"""
    file_path = PROCESSED_DATA_DIR / filename
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f" Datos guardados en: {file_path}")
    
def load_processed_data(filename="processed_data.csv"):
    """Carga datos procesados desde CSV"""
    file_path = PROCESSED_DATA_DIR / filename
    return pd.read_csv(file_path)