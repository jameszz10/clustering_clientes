# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 18:02:21 2026

@author: flyro
"""

import pandas as pd 
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from src.config import categorical_cols, numeric_cols

def data_procesada(df, numeric_cols, categorical_cols):
    
    print("verificar tipo de datos",df.dtypes)
    """revision de datos nulos"""
    print("Nulos por columna:\n", df.isnull().sum())
    # estadisticas categoricas
    for col in categorical_cols:
        print(f"\n{col.upper()}:")
        print(df[col].value_counts(normalize=True) * 100)
    # estadisticas numericas
    print(df[numeric_cols].describe())
    
    #escalamiento numericas
    X_num = df[numeric_cols]
    scaler_num = StandardScaler()
    X_num_scaled = scaler_num.fit_transform(X_num)
    
    #codificar categoricas
    one = OneHotEncoder(drop="first",sparse_output=False)
    cats_enc = one.fit_transform(df[categorical_cols])
    cat_encoded_df = pd.DataFrame(cats_enc, columns=one.get_feature_names_out(categorical_cols))
  
    return  X_num_scaled, cats_enc, scaler_num, one, cat_encoded_df 
    
    