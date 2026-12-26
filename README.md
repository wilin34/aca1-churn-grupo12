# ACA 1 — Predicción de abandono de clientes

**CUN · Aprendizaje Automático · Grupo 12 · Wilinton Esneyder Vargas Castro**

Este paquete contiene el notebook y una app Streamlit para comparar regresión logística, Random Forest y una red neuronal MLP en el conjunto de datos IBM Telco Customer Churn. El CSV se distribuye junto a los archivos y también puede recuperarse desde [IBM en GitHub](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv).

## Ejecución local

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook ACA1_Churn_Grupo12.ipynb
streamlit run app.py
```

## Archivos de entrega
- `ACA1_Churn_Grupo12.ipynb`: flujo de análisis reproducible y evaluación.
- `app.py`: simulador interactivo, comparación y predicción.
- `Telco-Customer-Churn.csv`: conjunto de datos utilizado.
- `Poster_ACA1_Grupo12.pdf`: resumen visual y resultados.

**Nota de publicación:** para cumplir el requisito de URL pública, subir el póster y enlazar la app/repositorio/video después de publicarlos en cuentas institucionales o personales. No se inventan enlaces públicos.
