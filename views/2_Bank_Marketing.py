import streamlit as st
import os

# Page-specific CSS only — global fonts/cards inherited from app.py
st.markdown("""
<style>
    .material-icons-inline {
        vertical-align: middle;
        font-size: 16px;
        margin-right: 4px;
    }
    .section-header {
        border-bottom: 2px solid rgba(16, 185, 129, 0.3);
        padding-bottom: 8px;
        margin-top: 30px;
        margin-bottom: 20px;
        color: #34d399;
        font-size: 22px;
        font-weight: 600;
    }
    .chart-box {
        background: rgba(30, 30, 47, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 25px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }
    .chart-title {
        font-size: 16px;
        font-weight: 600;
        color: #FFFFFF;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .chart-desc {
        font-size: 13px;
        color: #8A99AD;
        margin-top: 8px;
        line-height: 1.4;
    }
</style>
""", unsafe_allow_html=True)

st.title(":material/bar_chart: Propensão de Clientes para Campanha Bancária")
st.markdown("##### Dashboard de apoio à priorização comercial — modelo de propensão à contratação de depósito a prazo, treinado sem a variável *duration* para evitar vazamento de dados (data leakage).")

with st.container(border=True):
    st.markdown("### Ficha Técnica & Impacto de Negócio (Tech Stack & KPIs)")
    st.markdown("""
    * **Objetivo de Negócio:** Otimizar o budget de CAC (Custo de Aquisição de Cliente) direcionando as campanhas de marketing outbound apenas aos leads com maior propensão de conversão para depósito a prazo.
    * **Métricas Chave (KPIs):** Taxa de Conversão da Campanha, Ganho Acumulado (Gain Curve: 65,6% de captação no top 20% scores), Lift do 1º Decil (4.7x mais conversão que a média), CAC Otimizado.
    * **Modelagem e Metodologia:** Treinamento de **Random Forest Classifier** com remoção estrita da variável *duration* para mitigar **Data Leakage** (vazamento de dados). Geração de curvas de ganho e lift por decil para decisão comercial estratégica.
    * **Tecnologias & Frameworks:** Python, **Pandas**, **NumPy**, **Scikit-Learn** (pipelines de modelagem e avaliação), **Plotly** (visualização interativa de curvas de negócio) e **Streamlit**.
    """)
st.write(" ")

# Metric cards row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("""
    <div class="metric-card accent-green">
        <div class="metric-title">Clientes na Base</div>
        <div class="metric-value">41.188</div>
        <div class="metric-desc"><span class="material-icons material-icons-inline" style="color:#C1E1C1;">people</span> Clientes na base</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card accent-green">
        <div class="metric-title">Taxa de Conversão</div>
        <div class="metric-value">11,3%</div>
        <div class="metric-desc"><span class="material-icons material-icons-inline" style="color:#C1E1C1;">trending_up</span> Taxa de conversão geral</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card accent-green">
        <div class="metric-title">Performance (AUC)</div>
        <div class="metric-value">0,815</div>
        <div class="metric-desc"><span class="material-icons material-icons-inline" style="color:#C1E1C1;">model_training</span> ROC-AUC (Random Forest, sem duration)</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card accent-green">
        <div class="metric-title">Ganho Acumulado</div>
        <div class="metric-value">65,6%</div>
        <div class="metric-desc"><span class="material-icons material-icons-inline" style="color:#C1E1C1;">ads_click</span> Conversões capturadas priorizando 20% melhores scores</div>
    </div>
    """, unsafe_allow_html=True)

st.write(" ")

# Section 1: EDA
st.markdown('<div class="section-header">Perfil dos Clientes (Análise Exploratória)</div>', unsafe_allow_html=True)

# Row 1 of charts
eda_col1, eda_col2 = st.columns(2)
with eda_col1:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">pie_chart</span> Distribuição da Variável Alvo</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/01_distribuicao_target.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Distribuição da variável alvo. Taxa de conversão geral: 11,3%.</div>
    </div>
    """, unsafe_allow_html=True)

with eda_col2:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">bar_chart</span> Taxa de Conversão por Faixa de Idade</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/03_taxa_por_idade.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Taxa de conversão por faixa de idade. Clientes mais jovens e mais velhos tendem a converter mais.</div>
    </div>
    """, unsafe_allow_html=True)

# Row 2 of charts
eda_col3, eda_col4 = st.columns(2)
with eda_col3:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">badge</span> Taxa de Conversão por Profissão</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/04_taxa_por_profissao.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Taxa de conversão por profissão. Estudantes e aposentados se destacam na conversão.</div>
    </div>
    """, unsafe_allow_html=True)

with eda_col4:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">history</span> Resultado da Campanha Anterior</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/07_poutcome.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Resultado da campanha anterior. Sucesso em campanha anterior é o sinal mais forte da base.</div>
    </div>
    """, unsafe_allow_html=True)

# Row 3 of charts
eda_col5, eda_col6 = st.columns(2)
with eda_col5:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">credit_card</span> Empréstimo Pessoal x Financiamento Habitacional</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/06_loan_housing.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Empréstimo pessoal x Financiamento habitacional. Empréstimo pessoal ativo reduz a conversão.</div>
    </div>
    """, unsafe_allow_html=True)

with eda_col6:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">calendar_month</span> Conversão por Mês de Contato</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/08_taxa_por_mes.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Taxa de conversão mensal. Meses de transição como março, setembro e outubro apresentam alta performance.</div>
    </div>
    """, unsafe_allow_html=True)


# Section 2: Modelagem e Priorização
st.markdown('<div class="section-header">Modelagem e Priorização de Clientes</div>', unsafe_allow_html=True)

ml_col1, ml_col2 = st.columns(2)
with ml_col1:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">compare</span> Comparação de Modelos (Com x Sem Duration)</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/11_comparacao_modelos.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Comparação de modelos (com x sem duration). Random Forest tem o melhor ROC-AUC sem duration.</div>
    </div>
    """, unsafe_allow_html=True)

with ml_col2:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">query_stats</span> Curva de Ganho (Gain Curve)</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/14_curva_ganho.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Curva de ganho (Gain Curve). 20% dos clientes priorizados capturam 65,6% das conversões.</div>
    </div>
    """, unsafe_allow_html=True)

ml_col3, ml_col4 = st.columns(2)
with ml_col3:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">sort</span> Lift por Decil de Score</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/15_lift_por_decil.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Lift por decil de score. Lift de ~4,7x no decil de maior score.</div>
    </div>
    """, unsafe_allow_html=True)

with ml_col4:
    st.markdown("""
    <div class="chart-box">
        <div class="chart-title"><span class="material-icons" style="color:#C1E1C1;">leaderboard</span> Importância das Variáveis (Random Forest)</div>
    """, unsafe_allow_html=True)
    st.image("data/figures/16_importancia_variaveis.png", use_container_width=True)
    st.markdown("""
        <div class="chart-desc">Importância das variáveis (Random Forest). poutcome e indicadores macroeconômicos lideram a importância.</div>
    </div>
    """, unsafe_allow_html=True)

st.write("---")
st.markdown("<p style='text-align: center; color: #8A99AD; font-size: 11px;'>Bank Marketing Analytics · base UCI/OpenML (data_id=44234) · gerado a partir de notebook_eda.ipynb e notebook_modelagem.ipynb</p>", unsafe_allow_html=True)
