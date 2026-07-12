import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_diabetes
import numpy as np


# Page-specific CSS only — global fonts/cards inherited from app.py
st.markdown("""
<style>
    .material-icons-inline { vertical-align: middle; font-size: 16px; margin-right: 4px; }
</style>
""", unsafe_allow_html=True)


st.title(":material/trending_up: Risk Modeling Lab: Análise de Fatores Clínicos")
st.markdown("Neste assessment, aplicamos frameworks de **Estatística Descritiva e Análise de Correlação** para entender o pipeline de progressão da diabetes. Foco total em inferência data-driven para mitigar o downside de políticas de saúde e modelar o risco preventivo com alto ROI.")

with st.container(border=True):
    st.markdown("### Ficha Técnica & Impacto de Negócio (Tech Stack & KPIs)")
    st.markdown("""
    * **Objetivo de Negócio:** Identificar correlações e causabilidade estatística entre indicadores clínicos (como IMC e pressão arterial) e a progressão de doenças crônicas, suportando operadoras de saúde a desenharem políticas preventivas de alto LTV (Lifetime Value).
    * **Métricas Chave (KPIs):** Coeficiente de Correlação de Pearson, Erro Padrão da Regressão, IMC Médio da Coorte, Progressão Acumulada.
    * **Metodologia Estatística:** Modelagem de Regressão Linear Simples via OLS (Ordinary Least Squares), plotagem de matriz de correlação cruzada, análise de distribuição de cauda e downside risk.
    * **Tecnologias & Frameworks:** Python, **Pandas**, **NumPy**, **Scikit-Learn** (diabetes dataset), **Statsmodels** / OLS Engine, **Plotly Express** para visualização analítica (Trendlines, Heatmaps, Histograms).
    """)

@st.cache_data
def load_data():
    data = load_diabetes(as_frame=True)
    df = data.frame.copy()
    
    # Desnormalizar para melhor visualização (os dados originais do sklearn vêm padronizados)
    # Valores fictícios aproximados para fins de demonstração
    df['age'] = df['age'] * 100 + 50
    df['bmi'] = df['bmi'] * 100 + 25
    df['bp'] = df['bp'] * 100 + 100
    df['target'] = data.target
    
    # Traduzir colunas para português
    df = df.rename(columns={
        'age': 'idade',
        'sex': 'sexo',
        'bmi': 'imc_indice_massa',
        'bp': 'pressao_arterial',
        's1': 'colesterol_total',
        's2': 'ldl_colesterol_ruim',
        's3': 'hdl_colesterol_bom',
        's4': 'tch_tireoide',
        's5': 'ltg_lamotrigina',
        's6': 'glicose_sangue',
        'target': 'progressao_doenca_y'
    })
    return df

df = load_data()

c1, c2, c3 = st.columns(3)
c1.markdown(f'<div class="stat-card accent-cyan"><div class="stat-title">Tamanho da Coorte (Amostra)</div><div class="stat-val">{len(df)} Pacientes</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="stat-card accent-cyan"><div class="stat-title">Idade Média do Target</div><div class="stat-val">{df["idade"].mean():.1f} anos</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="stat-card accent-cyan"><div class="stat-title">Progressão Média (Baseline)</div><div class="stat-val">{df["progressao_doenca_y"].mean():.0f} un.</div></div>', unsafe_allow_html=True)

st.write("---")
st.markdown("### :material/search: Matriz de Correlação Clínica (Heatmap)")
corr = df.corr()
fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", title="Pearson Correlation Matrix")
fig_corr.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"), height=600)
st.plotly_chart(fig_corr, use_container_width=True)

st.markdown("A matriz evidencia o forte correlation cross-over do **IMC** e do **LTG** com a progressão da doença, o que é um deal breaker para tratamentos.")

st.write("---")
col_a, col_b = st.columns(2)

with col_a:
    st.markdown("### :material/bar_chart: Trendline: IMC vs. Progressão")
    fig_scatter = px.scatter(df, x="imc_indice_massa", y="progressao_doenca_y", trendline="ols", title="Regressão Linear (OLS Benchmark)", color="progressao_doenca_y", color_continuous_scale="Viridis", labels={"imc_indice_massa": "IMC (Índice de Massa Corporal)", "progressao_doenca_y": "Progressão do Target"})
    fig_scatter.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"))
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_b:
    st.markdown("### :material/trending_down: Distribuição do Downside")
    fig_hist = px.histogram(df, x="progressao_doenca_y", marginal="box", title="Target Distribution Breakdown", color_discrete_sequence=["#f87171"], labels={"progressao_doenca_y": "Nível de Progressão da Doença"})
    fig_hist.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"))
    st.plotly_chart(fig_hist, use_container_width=True)

st.info(":material/lightbulb: **Takeaway / Action Item:** Pacientes no topo do range de IMC devem entrar no pipeline de prioridade para campanhas preventivas visando um lifetime value (LTV) de saúde maior.")
