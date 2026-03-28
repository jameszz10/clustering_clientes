# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 17:07:36 2026

@author: flyro
"""

from pathlib import Path

#directorios base

BASE_DIR = Path(__file__).parent.parent 
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


categorical_cols = [
    'job', 'marital', 'education', 'default', 'housing', 'loan'
    ]
numeric_cols = ['age', 'balance', 'campaign', 'pdays', 'previous']