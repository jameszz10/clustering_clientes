# -*- coding: utf-8 -*-
"""
Created on Fri Mar 20 16:16:36 2026

@author: flyro
"""

from sklearn.decomposition import PCA
import pandas as pd
from sklearn.cluster import KMeans
from src.config import categorical_cols, numeric_cols
import numpy as np

def modelo_kmeans_pca(df, X_num_scaled, cat_enc):
    """
    Aplica PCA y KMeans clustering con parámetros ya optimizados
    
    Parámetros:
    - df: DataFrame original (con las columnas originales)
    - X_num_scaled: variables numéricas escaladas
    - cat_enc: variables categóricas codificadas
    
    Retorna:
    - df con columna 'cluster' y 'segmento'
    - pca_final: modelo PCA entrenado
    - kmeans_final: modelo KMeans entrenado
    """
    
    # 1. Unir datos
    X_all = np.hstack([X_num_scaled, cat_enc])
    
    # 2. PCA final con 6 componentes (ya decidido)
    print("=== APLICANDO PCA ===")
    pca_final = PCA(n_components=6)
    X_pca_final = pca_final.fit_transform(X_all)
    print(f"Varianza explicada: {sum(pca_final.explained_variance_ratio_)*100:.1f}%")
    
    # 3. KMeans con k=4 (ya decidido)
    print("\n=== ENTRENANDO KMEANS ===")
    kmeans_final = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['cluster'] = kmeans_final.fit_predict(X_pca_final)
    
    # 4. Perfiles de clusters
    print("\n=== PERFIL NUMÉRICO DE CLUSTERS ===")
    perfil_num = df.groupby('cluster')[numeric_cols].mean().round(2)
    print(perfil_num)
    
    print("\n=== PERFIL CATEGÓRICO DE CLUSTERS (%) ===")
    for col in categorical_cols:
        print(f"\n{col.upper()}:")
        print(pd.crosstab(df['cluster'], df[col], normalize='index').round(3) * 100)
    
    # 5. Asignar nombres comerciales a los clusters
    mapa_segmentos = {
        0: "Jubilados y trabajadores (balance bajo)",
        1: "Alto valor (profesionales con dinero)",
        2: "Jóvenes propietarios (casa propia, poco dinero)",
        3: "Alta interacción (muchos contactos, bajo balance)"
    }
    
    df["segmento"] = df["cluster"].map(mapa_segmentos)
    
    # 6. Distribución de segmentos
    print("\n=== DISTRIBUCIÓN DE SEGMENTOS ===")
    print(df['segmento'].value_counts())
    print("\n=== PORCENTAJES ===")
    print(df['segmento'].value_counts(normalize=True).round(3) * 100)
    
    return df, pca_final, kmeans_final