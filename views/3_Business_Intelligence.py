import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_wine


# Page-specific CSS only — global fonts/cards inherited from app.py
st.markdown("""
<style>
    .material-icons-inline { vertical-align: middle; font-size: 16px; margin-right: 4px; }
</style>
""", unsafe_allow_html=True)


st.title(":material/bar_chart: Executive BI: Otimização de Portfólio")
st.markdown("Este dashboard executivo faz um deep-dive no perfil químico de três diferentes cultivares para suportar o **Decision-Making** na produção. O target principal é identificar patterns de qualidade (como *teor alcoólico* e *flavonoides*) para garantir o fit-to-market e alavancar a rentabilidade do nosso core business.")

with st.container(border=True):
    st.markdown("### Ficha Técnica & Impacto de Negócio (Tech Stack & KPIs)")
    st.markdown("""
    * **Objetivo de Negócio:** Consolidar métricas químicas e industriais em um dashboard executivo interativo de suporte à decisão (decision-making) para controle de qualidade física e fit-to-market de safras premium.
    * **Métricas Chave (KPIs):** Teor Alcoólico Médio (%), Concentração de Flavonoides, Distribuição de Prolina por Cultivar, Amostras Filtradas dinamicamente.
    * **Data Engineering & Wrangling:** Processamento de dados estruturados (**Wine Dataset**), renomeação e padronização de variáveis químicas, filtros dinâmicos reativos com Streamlit Slicers.
    * **Tecnologias & Frameworks:** Python, **Pandas** para transformação e agregação de dados, **Plotly Express** para gráficos de distribuição e dispersão interativos (Boxplot, Histograma, Scatter 3D) e **Streamlit** (reatividade nativa do frontend).
    """)

# Load Data
@st.cache_data
def load_data():
    data = load_wine(as_frame=True)
    df = data.frame.copy()
    # Traduzindo colunas para português conforme solicitado
    df = df.rename(columns={
        'alcohol': 'teor_alcoolico',
        'malic_acid': 'acido_malico',
        'ash': 'cinzas',
        'alcalinity_of_ash': 'alcalinidade_cinzas',
        'magnesium': 'magnesio',
        'total_phenols': 'fenois_totais',
        'flavanoids': 'flavonoides',
        'nonflavanoid_phenols': 'fenois_nao_flavonoides',
        'proanthocyanins': 'proantocianidinas',
        'color_intensity': 'intensidade_cor',
        'hue': 'matiz',
        'od280/od315_of_diluted_wines': 'od280_od315_diluidos',
        'proline': 'prolina'
    })
    df["classe"] = df["target"].map({0: "Cultivar Premium (A)", 1: "Cultivar Standard (B)", 2: "Cultivar Experimental (C)"})
    return df

df = load_data()

# Main Page Filters
with st.container(border=True):
    st.markdown("##### :material/tune: Dashboard Slicers")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        classes = st.multiselect("Selecione os Targets (Cultivares)", options=df["classe"].unique().tolist(), default=df["classe"].unique().tolist())
    with col_f2:
        alcohol_range = st.slider("Faixa de Teor Alcoólico (%)", float(df["teor_alcoolico"].min()), float(df["teor_alcoolico"].max()), (float(df["teor_alcoolico"].min()), float(df["teor_alcoolico"].max())))

df_f = df[df["classe"].isin(classes) & df["teor_alcoolico"].between(*alcohol_range)]

if df_f.empty:
    st.warning("No data found para os filtros aplicados.")
    st.stop()

# KPIs
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="kpi-card accent-purple"><div class="kpi-title">Amostras Analisadas</div><div class="kpi-val">{len(df_f)}</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="kpi-card accent-purple"><div class="kpi-title">Álcool Médio (%)</div><div class="kpi-val">{df_f["teor_alcoolico"].mean():.1f}%</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="kpi-card accent-purple"><div class="kpi-title">Fenóis Totais (Avg)</div><div class="kpi-val">{df_f["fenois_totais"].mean():.2f}</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="kpi-card accent-purple"><div class="kpi-title">Intensidade Cor (Peak)</div><div class="kpi-val">{df_f["intensidade_cor"].max():.1f}</div></div>', unsafe_allow_html=True)

st.write("---")

# Charts
col_a, col_b = st.columns(2)
with col_a:
    fig1 = px.bar(df_f.groupby("classe")["teor_alcoolico"].mean().reset_index(), x="classe", y="teor_alcoolico", color="classe", title="Benchmark: Teor Alcoólico Médio por Cultivar", text_auto='.2f')
    fig1.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"), xaxis_title="", yaxis_title="Teor Alcoólico (%)")
    st.plotly_chart(fig1, use_container_width=True)

with col_b:
    fig2 = px.scatter(df_f, x="intensidade_cor", y="flavonoides", color="classe", size="teor_alcoolico", title="Correlation Matrix: Cor vs Flavonoides (Tamanho = Álcool)")
    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"), xaxis_title="Intensidade da Cor", yaxis_title="Flavonoides")
    st.plotly_chart(fig2, use_container_width=True)

col_c, col_d = st.columns(2)
with col_c:
    fig3 = px.box(df_f, x="classe", y="prolina", color="classe", title="Spread de Qualidade: Distribuição de Prolina")
    fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"), xaxis_title="", yaxis_title="Prolina")
    st.plotly_chart(fig3, use_container_width=True)

with col_d:
    fig4 = px.histogram(df_f, x="magnesio", color="classe", barmode="overlay", title="Concentration Breakdown: Magnésio")
    fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"), xaxis_title="Magnésio", yaxis_title="Contagem")
    st.plotly_chart(fig4, use_container_width=True)

st.markdown("### :material/database: Raw Data / Dataset Consolidation")
st.dataframe(df_f, use_container_width=True)
