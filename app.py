import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, recall_score, f1_score
from sklearn.base import clone

URL="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
st.set_page_config(page_title="Riesgo de abandono | Grupo 12",page_icon="📊",layout="wide")
st.title("Predicción de abandono de clientes")
st.caption("ACA 1 · Aprendizaje Automático · Grupo 12 · Wilinton Esneyder Vargas Castro")
@st.cache_data
def load():
    try: return pd.read_csv("Telco-Customer-Churn.csv")
    except FileNotFoundError: return pd.read_csv(URL)
@st.cache_resource
def train(data):
    df=data.drop(columns=["customerID"],errors="ignore").copy(); df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce"); y=(df.pop("Churn")=="Yes").astype(int); X=df
    nums=X.select_dtypes(include=np.number).columns.tolist(); cats=X.select_dtypes(exclude=np.number).columns.tolist()
    prep=ColumnTransformer([("n",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),nums),("c",Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(handle_unknown="ignore"))]),cats)])
    estimators={"Regresión logística":LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42),"Random Forest":RandomForestClassifier(n_estimators=300,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1),"Red neuronal MLP":MLPClassifier(hidden_layer_sizes=(64,32),alpha=.001,early_stopping=True,max_iter=250,random_state=42)}
    Xa,Xb,ya,yb=train_test_split(X,y,test_size=.2,stratify=y,random_state=42); pipes={}; rows=[]
    for n,m in estimators.items():
        p=Pipeline([("prep",clone(prep)),("model",m)]); p.fit(Xa,ya); pipes[n]=p; pr=p.predict(Xb); pb=p.predict_proba(Xb)[:,1]; rows.append({"Modelo":n,"Recall":recall_score(yb,pr),"F1":f1_score(yb,pr),"ROC-AUC":roc_auc_score(yb,pb)})
    return pipes,pd.DataFrame(rows).sort_values("ROC-AUC",ascending=False)
data=load(); pipes,metrics=train(data)
st.write("La herramienta estima probabilidad de abandono; es una demostración académica y no sustituye la validación de negocio.")
a,b,c=st.columns(3); a.metric("Clientes",f"{len(data):,}"); b.metric("Tasa de abandono",f"{(data.Churn=='Yes').mean():.1%}"); c.metric("Variables",str(data.shape[1]-2))
st.subheader("Comparación de modelos"); st.dataframe(metrics.style.format({"Recall":"{:.3f}","F1":"{:.3f}","ROC-AUC":"{:.3f}"}),use_container_width=True)
model=st.selectbox("Modelo",list(pipes)); st.subheader("Simulador de perfil")
row=data.drop(columns=["customerID","Churn"]).iloc[0].copy()
with st.form("form"):
    left,right=st.columns(2); vals={}
    for i,col in enumerate(row.index):
        with (left if i%2==0 else right):
            if col=="tenure": vals[col]=st.slider("Antigüedad (meses)",0,72,int(row[col]))
            elif col=="MonthlyCharges": vals[col]=st.number_input("Cargo mensual",0.0,200.0,float(row[col]))
            elif col=="TotalCharges": vals[col]=st.number_input("Cargos acumulados",0.0,10000.0,float(pd.to_numeric(row[col],errors="coerce") or 0))
            elif col=="SeniorCitizen": vals[col]=st.selectbox("Adulto mayor",[0,1],index=int(row[col]))
            else: vals[col]=st.selectbox(col,data[col].dropna().astype(str).unique().tolist(),index=0)
    go=st.form_submit_button("Calcular riesgo")
if go:
    sample=pd.DataFrame([vals]); risk=pipes[model].predict_proba(sample)[0,1]; st.metric("Probabilidad estimada de abandono",f"{risk:.1%}"); st.progress(float(risk)); st.info("Riesgo alto" if risk>=.5 else "Riesgo menor al umbral de 50%. El umbral es ajustable según costos de negocio.")
st.caption("Datos: IBM Telco Customer Churn (muestra ficticia); predicciones no causales.")
