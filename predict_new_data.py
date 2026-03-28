# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 18:55:14 2026

@author: flyro
"""

# predict_new_data.py
"""
Módulo para predecir clusters en nuevos datos.
Contiene una función reutilizable y un ejemplo de uso.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys

# Agregar la raíz del proyecto al path
sys.path.append(str(Path(__file__).parent))

from src.config import MODELS_DIR, PROCESSED_DATA_DIR
from src.config import numeric_cols, categorical_cols


# ============================================
# 1. FUNCIÓN REUTILIZABLE (el corazón)
# ============================================

def predecir_nuevos_datos(df_nuevo):
    """
    Aplica el modelo entrenado a un DataFrame de nuevos datos.
    
    Parámetros:
    - df_nuevo: DataFrame con las mismas columnas que el entrenamiento
    
    Retorna:
    - DataFrame original + columnas 'cluster' y 'segmento'
    """
    
    # 1. Cargar modelos entrenados
    print(" Cargando modelos...")
    pca = joblib.load(MODELS_DIR / "pca_model.pkl")
    kmeans = joblib.load(MODELS_DIR / "kmeans_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler_num.pkl")
    encoder = joblib.load(MODELS_DIR / "encoder_cat.pkl")
    
    # 2. Preprocesar nuevos datos
    print(" Preprocesando nuevos datos...")
    
    # Escalar numéricas
    X_num = df_nuevo[numeric_cols].values
    X_num_scaled = scaler.transform(X_num)
    
    # Codificar categóricas
    cat_encoded = encoder.transform(df_nuevo[categorical_cols])
    
    # 3. Aplicar PCA
    print(" Aplicando PCA...")
    X_all = np.hstack([X_num_scaled, cat_encoded])
    X_pca = pca.transform(X_all)
    
    # 4. Predecir clusters
    print(" Prediciendo clusters...")
    df_nuevo = df_nuevo.copy()  # Evitar modificar el original
    df_nuevo['cluster'] = kmeans.predict(X_pca)
    
    # 5. Asignar segmentos
    mapa_segmentos = {
        0: "Jubilados y trabajadores (balance bajo)",
        1: "Alto valor (profesionales con dinero)",
        2: "Jóvenes propietarios (casa propia, poco dinero)",
        3: "Alta interacción (muchos contactos, bajo balance)"
    }
    df_nuevo['segmento'] = df_nuevo['cluster'].map(mapa_segmentos)
    
    return df_nuevo


# ============================================
# 2. FUNCIÓN PARA GUARDAR RESULTADOS
# ============================================

def guardar_resultados(df, nombre_archivo="nuevos_clientes_clusterizados.csv"):
    """Guarda el DataFrame con resultados"""
    output_path = PROCESSED_DATA_DIR / nombre_archivo
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅Resultados guardados en: {output_path}")


if __name__ == "__main__":
    
    print("=" * 60)
    print("🚀 PREDICCIÓN EN NUEVOS DATOS")
    print("=" * 60)
    
    # Aquí puedes cambiar la ruta según tu archivo
    ARCHIVO_ENTRADA = "C:\\Users\\flyro\\OneDrive\\Documentos\\data sets cd\\bank.csv"
    
    # Cargar datos
    print(f"\n Cargando datos desde: {ARCHIVO_ENTRADA}")
    df_nuevo = pd.read_csv(ARCHIVO_ENTRADA, sep=',')
    
    # Predecir
    print("\n Generando predicciones...")
    df_resultado = predecir_nuevos_datos(df_nuevo)
    
    # Mostrar resumen
    print("\n=== DISTRIBUCIÓN DE SEGMENTOS ===")
    print(df_resultado['segmento'].value_counts())
    
    # Guardar
    guardar_resultados(df_resultado)
    
    print("\n Proceso completado")
    
    