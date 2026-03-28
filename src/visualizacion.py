# -*- coding: utf-8 -*-
"""
Created on Wed Mar 25 14:29:40 2026

@author: flyro
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from src.config import FIGURES_DIR, categorical_cols, numeric_cols

def plot_num_distributions(df, numeric_cols):
    """Distribuciones de variables numéricas"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()  # Aplanar para fácil acceso
    
    for i, col in enumerate(numeric_cols):
        df[col].hist(ax=axes[i], bins=30, edgecolor="black")
        axes[i].set_title(f"Distribución de {col}")
        axes[i].set_xlabel(col)
    
    # Ocultar ejes vacíos
    for j in range(len(numeric_cols), len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def boxplot_variables_num(df, numeric_cols):
    """Boxplots de variables numéricas"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, col in enumerate(numeric_cols):
        axes[i].boxplot(df[col])
        axes[i].set_title(f"Boxplot de {col}")
        axes[i].set_ylabel(col)
    
    for j in range(len(numeric_cols), len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def frecuencias_cat_var(df, categorical_cols):
    """Frecuencias de variables categóricas"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, col in enumerate(categorical_cols):
        df[col].value_counts().plot(kind='bar', ax=axes[i])
        axes[i].set_title(f'Frecuencia de {col}')
        axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=45)
    
    for j in range(len(categorical_cols), len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def matriz_corr(df, numeric_cols):
    """Matriz de correlación"""
    plt.figure(figsize=(10, 8))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
    plt.title('Matriz de Correlación - Variables Numéricas')
    plt.show()

def plot_pca(X_pca, title="PCA - Todas las variables"):
    """Gráfico PCA (recibe X_pca como parámetro)"""
    plt.figure(figsize=(10, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5, s=5)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.show()

def plot_silhouette_inertias(K_range, inertias, silhouettes):
    """Gráfico de silueta e inercia"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Inercia
    axes[0].plot(K_range, inertias, 'bo-')
    axes[0].set_xlabel('Número de clusters (k)')
    axes[0].set_ylabel('Inercia')
    axes[0].set_title('Método del Codo')
    axes[0].grid(True)
    
    # Silhouette
    axes[1].plot(K_range, silhouettes, 'ro-')
    axes[1].set_xlabel('Número de clusters (k)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Score (mayor = mejor)')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.show()          
        
        
        
        
        
    
    