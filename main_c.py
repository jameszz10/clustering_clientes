# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 17:07:31 2026

@author: flyro
"""

# ============================================
# 1. IMPORTACIONES NECESARIAS
# ============================================
import pandas as pd  # Para manejar datos
from pathlib import Path  # Para manejar rutas
import sys  # Para modificar el path de Python
sys.path.append(str(Path(__file__).parent))  # Agrega la carpeta actual al path para poder importar src

# Importaciones de nuestros módulos
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR  # Rutas
from src.config import numeric_cols, categorical_cols  # Listas de columnas
from src.data_loader import load_raw_data, save_processed_data  # Cargar y guardar datos
from src.feature_engineering import data_procesada  # Preprocesamiento
from src.model import modelo_kmeans_pca  # Modelo
from src.visualizacion import (  # Gráficos
    plot_num_distributions, boxplot_variables_num,
    frecuencias_cat_var, matriz_corr, plot_pca,
    plot_silhouette_inertias
)


# ============================================
# 2. FUNCIÓN PRINCIPAL (orquestador)
# ============================================
def main():
    """
    Función principal que ejecuta todo el pipeline:
    1. Carga datos
    2. Análisis exploratorio (gráficos)
    3. Preprocesamiento (escalado, encoding)
    4. Modelado (PCA + KMeans)
    5. Guardado de resultados
    """
    
    print("=" * 60)
    print(" INICIANDO PROYECTO DE CLUSTERING")
    print("=" * 60)
    
    # ============================================
    # 3. CARGA DE DATOS
    # ============================================
    print("\n PASO 1: Cargando datos...")
    df = load_raw_data("bank-full.csv")  # Carga el archivo CSV desde data/raw/
    print(f" Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
    print(f" Columnas disponibles: {list(df.columns)}")
    
    
    # ============================================
    # 4. ANÁLISIS EXPLORATORIO (EDA)
    # ============================================
    print("\n PASO 2: Análisis exploratorio...")
    
    # Gráfico 1: Histogramas de variables numéricas
    print("   → Distribuciones numéricas")
    plot_num_distributions(df, numeric_cols)
    
    # Gráfico 2: Boxplots para detectar outliers
    print("   → Boxplots de variables numéricas")
    boxplot_variables_num(df, numeric_cols)
    
    # Gráfico 3: Frecuencias de variables categóricas
    print("   → Frecuencias de variables categóricas")
    frecuencias_cat_var(df, categorical_cols)
    
    # Gráfico 4: Matriz de correlación
    print("   → Matriz de correlación")
    matriz_corr(df, numeric_cols)
    
    
    # ============================================
    # 5. PREPROCESAMIENTO
    # ============================================
    print("\n PASO 3: Preprocesamiento...")
    
    # Llamamos a la función que:
    # - Escala variables numéricas
    # - Codifica variables categóricas (OneHotEncoder)
    # - Devuelve los datos transformados y los objetos para usar después
    X_num_scaled, cat_encoded, scaler, encoder, cat_encoded_df = data_procesada(
        df, numeric_cols, categorical_cols
    )
    
    print(f" Datos numéricos escalados: {X_num_scaled.shape}")
    print(f" Datos categóricos codificados: {cat_encoded.shape}")
    
    
    # ============================================
    # 6. MODELADO (PCA + KMEANS)
    # ============================================
    print("\n PASO 4: Modelado...")
    
    # Llamamos a la función que:
    # - Aplica PCA (exploratorio y final)
    # - Busca el número óptimo de clusters
    # - Entrena KMeans
    # - Muestra perfiles de clusters
    df_resultado, pca_modelo, kmeans_modelo = modelo_kmeans_pca(
        df, X_num_scaled, cat_encoded
    )
    
    print(f" Modelo entrenado. Clusters asignados: {df_resultado['cluster'].nunique()}")
    
    
    # ============================================
    # 7. GUARDADO DE RESULTADOS
    # ============================================
    print("\n PASO 5: Guardando resultados...")
    
    # Guardar DataFrame con clusters
    save_processed_data(df_resultado, "clientes_clusterizados.csv")
    
    # Guardar modelos entrenados (opcional, para usar después)
    import joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pca_modelo, MODELS_DIR / "pca_model.pkl")
    joblib.dump(kmeans_modelo, MODELS_DIR / "kmeans_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler_num.pkl")
    joblib.dump(encoder, MODELS_DIR / "encoder_cat.pkl")
    print(f" Modelos guardados en: {MODELS_DIR}")
    
    
    # ============================================
    # 8. VISUALIZACIÓN FINAL
    # ============================================
    print("\n PASO 6: Visualización final...")
    
    # Necesitamos calcular X_pca_final para graficar
    # (esto ya se hizo dentro de modelo_kmeans_pca, pero no lo devolvimos)
    # Por eso, vamos a recalcularlo rápidamente:
    import numpy as np
    X_all = np.hstack([X_num_scaled, cat_encoded])
    X_pca_final = pca_modelo.transform(X_all)  # Usamos el pca ya entrenado
    
    # Graficar PCA
    plot_pca(X_pca_final, title="PCA final - 6 componentes")
    
    # También podrías graficar la silueta si guardaste los valores
    # (esto requeriría modificar modelo_kmeans_pca para que devuelva también K_range, inertias, silhouettes)
    
    print("\n" + "=" * 60)
    print(" PROYECTO COMPLETADO CON ÉXITO")
    print("=" * 60)
    
    return df_resultado, pca_modelo, kmeans_modelo


# ============================================
# 9. PUNTO DE ENTRADA
# ============================================
if __name__ == "__main__":
    # Esto se ejecuta SOLO si corres este archivo directamente
    # (no si lo importas como módulo)
    df_final, pca, kmeans = main()