# ACA 1 — Predicción de abandono de clientes

**CUN · Aprendizaje Automático · Grupo 12 · Wilinton Esneyder Vargas Castro**

Proyecto reproducible para comparar regresión logística, Random Forest y red neuronal MLP en IBM Telco Customer Churn.

- **Aplicación Streamlit (enlace temporal):** https://8501-iel9ar0iq7auoa392d6yu-42796270.us5.manus.computer/
- **Repositorio público:** https://github.com/wilin34/aca1-churn-grupo12
- **Póster académico:** `Poster_ACA1_Grupo12.pdf`
- **Notebook:** `ACA1_Churn_Grupo12.ipynb`

La app está servida desde una sesión temporal; el enlace funciona mientras el entorno permanezca activo y puede dejar de estar disponible si la sesión se detiene o hiberna.

## Ejecución local

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook ACA1_Churn_Grupo12.ipynb
streamlit run app.py
```

Datos: IBM Telco Customer Churn, conjunto de ejemplo público para uso académico.
