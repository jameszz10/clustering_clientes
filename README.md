# Proyecto de clustering de clientes 

## descripción 

Segmentación de clientes bancarios usando principalmente KMeans y PCA para identificar perfiles de comportamiento

## Estructura del proyecto


- `src/`: Módulos de código
- `data/`: Datos crudos y procesados
- `models/`: Modelos entrenados
- `main.py`: Entrenamiento del modelo
- `predict_new_data.py`: Predicción en nuevos datos

## Cómo usar
1. Entrenar modelo: `python main.py`
2. Predecir nuevos datos: `python predict_new_data.py`

## Resultados
- 4 segmentos identificados
- Silhouette score: 0.255