import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc


# Page-specific CSS only — global fonts/cards inherited from app.py
st.markdown("""
<style>
    .material-icons-inline { vertical-align: middle; font-size: 16px; margin-right: 4px; }
    .ml-panel {
        border-top: 3px solid #f97316;
    }
</style>
""", unsafe_allow_html=True)

st.title(":material/model_training: Decision Support System: Predictive Health Tech")
st.markdown("Setup e deployment simulado de um **Random Forest Classifier** robusto para detectar anomalias severas. O framework foca 100% no assessment de ROC-AUC, Matriz de Confusão e Feature Importance, garantindo a validação do pipeline antes do roll-out no mercado e mitigando compliance risks associados a falsos negativos.")

with st.container(border=True):
    st.markdown("### Ficha Técnica & Impacto de Negócio (Tech Stack & KPIs)")
    st.markdown("""
    * **Objetivo de Negócio:** Desenvolver um Sistema de Suporte a Decisão Clínica (DSS) focado em minimizar custos médicos severos causados por falsos negativos no diagnóstico precoce de patologias críticas.
    * **Métricas Chave (KPIs):** Acurácia Geral (Holdout: 95.9%), ROC-AUC (0.992), Taxa de Falsos Negativos (Downside Risk).
    * **Algoritmos & Pipelines:** Treinamento supervisionado de **Random Forest Classifier**, avaliação via Curva ROC (True Positive Rate vs. False Positive Rate), Matriz de Confusão e Gini Importance.
    * **Tecnologias & Frameworks:** Python, **Scikit-Learn**, **Pandas**, **NumPy**, **Plotly Express** e **Plotly Graph Objects** para visualizações avançadas de modelagem (curvas e matrizes).
    """)

@st.cache_resource
def train_model():
    data = load_breast_cancer()
    # Traduzir nomes das features para portugues (substituindo spaces por underscores e termos tecnicos)
    pt_cols = []
    for col in data.feature_names:
        c = col.replace("mean ", "media_").replace("worst ", "pior_").replace("error ", "erro_")
        c = c.replace("radius", "raio").replace("texture", "textura").replace("perimeter", "perimetro")
        c = c.replace("area", "area").replace("smoothness", "suavidade").replace("compactness", "compacidade")
        c = c.replace("concavity", "concavidade").replace("concave points", "pontos_concavos").replace("symmetry", "simetria")
        c = c.replace("fractal dimension", "dimensao_fractal")
        pt_cols.append(c)
        
    X = pd.DataFrame(data.data, columns=pt_cols)
    y = data.target  # 0: maligno, 1: benigno
    # Inverter para que 1 seja Maligno (Positivo) e 0 Benigno
    y = 1 - y 
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    y_probs = rf.predict_proba(X_test)[:, 1]
    
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)
    
    importances = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    return cm, fpr, tpr, roc_auc, importances, rf.score(X_test, y_test)

cm, fpr, tpr, roc_auc, importances, acc = train_model()

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Acurácia no Teste (Holdout)", f"{acc*100:.1f}%")
col_m2.metric("Área sob a Curva (ROC-AUC)", f"{roc_auc:.3f}")
col_m3.metric("Falso Negativos (Severe Risk)", cm[1][0])

st.write("---")

col_a, col_b = st.columns(2)

with col_a:
    st.markdown("### :material/ads_click: Matriz de Confusão / Risk Matrix")
    fig_cm = px.imshow(
        cm, 
        text_auto=True, 
        color_continuous_scale='Blues',
        labels=dict(x="Output do Algoritmo", y="Target Real (Ground Truth)"),
        x=['Baseline (Neg)', 'Alerta (Pos)'],
        y=['Baseline (Neg)', 'Alerta (Pos)']
    )
    fig_cm.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"))
    st.plotly_chart(fig_cm, use_container_width=True)

with col_b:
    st.markdown("### :material/trending_up: Curva ROC (Trade-off Analysis)")
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'Random Forest (AUC = {roc_auc:.3f})', line=dict(color='#4ade80', width=3)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='#8A99AD'), name='Benchmark Aleatório'))
    fig_roc.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"),
        xaxis_title="FPR (False Positive Rate)", yaxis_title="TPR (True Positive Rate)",
        height=400
    )
    st.plotly_chart(fig_roc, use_container_width=True)

st.write("---")
st.markdown("### :material/key: Driver Analysis (Feature Importance)")
fig_imp = px.bar(importances.head(10), x='Importance', y='Feature', orientation='h', title="Top 10 Drivers do Modelo (Gini Importance)")
fig_imp.update_layout(yaxis={'categoryorder':'total ascending'}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"))
st.plotly_chart(fig_imp, use_container_width=True)
