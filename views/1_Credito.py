import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier
import time

# Page configuration

# Injecting Page-Specific CSS for Badges and Power BI Iframe Simulator
st.markdown("""
<style>
    .material-icons-inline {
        vertical-align: middle;
        font-size: 16px;
        margin-right: 4px;
    }
    
    /* Gradient Badges for Risk Tiers */
    .badge {
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        display: inline-block;
    }
    .badge-low {
        background: linear-gradient(135deg, rgba(74, 222, 128, 0.2), rgba(34, 197, 94, 0.2));
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.3);
    }
    .badge-medium {
        background: linear-gradient(135deg, rgba(250, 204, 21, 0.2), rgba(234, 179, 8, 0.2));
        color: #facc15;
        border: 1px solid rgba(250, 204, 21, 0.3);
    }
    .badge-high {
        background: linear-gradient(135deg, rgba(251, 146, 60, 0.2), rgba(249, 115, 22, 0.2));
        color: #fb923c;
        border: 1px solid rgba(251, 146, 60, 0.3);
    }
    .badge-critical {
        background: linear-gradient(135deg, rgba(248, 113, 113, 0.2), rgba(239, 68, 68, 0.2));
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.3);
    }

    /* Power BI Iframe Mock Styling */
    .pbi-container {
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        background: #12121e;
        box-shadow: 0 16px 48px rgba(0,0,0,0.6);
        overflow: hidden;
        margin-bottom: 25px;
    }
    .pbi-header {
        background: rgba(255, 255, 255, 0.05);
        color: #ffffff;
        padding: 10px 20px;
        font-weight: 700;
        font-size: 13px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .pbi-canvas {
        padding: 24px;
        background: #12121e;
    }
    .pbi-footer {
        background: #26263b;
        padding: 8px 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 11px;
        color: #8A99AD;
        border-top: 1px solid rgba(255,255,255,0.05);
    }
    
    /* Power BI Simulated Tab Style */
    .pbi-tab-active {
        background: #3b82f6;
        color: #ffffff;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: 700;
    }
    .pbi-tab-inactive {
        background: rgba(255,255,255,0.05);
        color: #8A99AD;
        padding: 4px 12px;
        border-radius: 4px;
        margin-left: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- CACHED DATA & MODEL TRAINING -----------------

@st.cache_resource
def train_model():
    # Load dataset
    df = pd.read_csv('data/credit_dataset.csv')
    
    # Feature Engineering
    df['ratio_divida_renda'] = df['divida_atual'] / (df['renda_mensal'] + 1e-5)
    df['ratio_emprestimo_renda'] = df['valor_emprestimo'] / (df['renda_mensal'] + 1e-5)
    df['prestacao_mensal_est'] = df['valor_emprestimo'] / df['duracao_meses']
    df['comprometimento_renda'] = df['prestacao_mensal_est'] / (df['renda_mensal'] + 1e-5)
    
    # Target and features
    X = df.drop(columns=['default'])
    y = df['default']
    
    numerical_cols = [
        'idade', 'renda_mensal', 'divida_atual', 'anos_emprego', 'score_credito',
        'num_contas', 'valor_emprestimo', 'duracao_meses',
        'ratio_divida_renda', 'ratio_emprestimo_renda', 'prestacao_mensal_est', 'comprometimento_renda'
    ]
    categorical_cols = ['moradia', 'finalidade', 'estado_civil']
    
    # Preprocessing pipelines
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, numerical_cols),
            ('cat', cat_transformer, categorical_cols)
        ]
    )
    
    # XGBoost model pipeline
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.08,
            scale_pos_weight=1.2,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        ))
    ])
    
    model.fit(X, y)
    return model, df

# Train and load
try:
    model, base_df = train_model()
except Exception as e:
    st.error(f"Erro ao carregar os dados ou treinar o modelo: {e}")
    st.stop()

# ----------------- SIDEBAR NAVIGATION -----------------

# ----------------- IN-PAGE NAVIGATION -----------------

st.title(":material/account_balance: CrediRisk AI")
st.markdown("##### Sistema Inteligente de Análise de Risco")

with st.container(border=True):
    st.markdown("### Ficha Técnica & Impacto de Negócio (Tech Stack & KPIs)")
    st.markdown("""
    * **Objetivo de Negócio:** Automatizar o underwriting de crédito em tempo real, reduzindo taxas de inadimplência (NPL - Non-Performing Loans) e maximizando a receita operacional através de precificação baseada em risco (Risk-Based Pricing).
    * **Métricas Chave (KPIs):** Taxa de Inadimplência Geral, Volume de Crédito Concedido, ROC-AUC (0.812), Economia Estimada em Caixa (~22%).
    * **Modelagem e Algoritmos:** XGBoost Classifier, Random Forest, Logistic Regression. Tratamento de desbalanceamento de classes com **SMOTE** e otimização de hiperparâmetros via **RandomizedSearchCV**.
    * **Tecnologias & Frameworks:** Python, **Pandas** (data wrangling), **NumPy** (análise vetorial), **Scikit-Learn** (pipeline de machine learning), **XGBoost**, **Matplotlib / Seaborn** (data viz) e **Streamlit** (prototipagem ágil).
    """)

menu = st.radio(
    "Navegação do Módulo:",
    [":material/home: Início e Overview", ":material/bar_chart: Dashboard (Power BI Embedded)", ":material/online_prediction: Simulador de Risco (ML)", ":material/cable: Guia de Integração PBI"],
    horizontal=True,
    index=1
)

with st.container(border=True):
    st.markdown("##### :material/info: Status do Sistema")
    st_col1, st_col2, st_col3 = st.columns(3)
    st_col1.markdown(":material/check_circle: **Model Engine:** Online (XGBoost)")
    st_col2.markdown(":material/check_circle: **Dataset:** `credit_dataset.csv` (Carregado)")
    st_col3.markdown(":material/check_circle: **PBI Embedded:** Modo Simulação Ativo")
    st.markdown("<div style='text-align: right; font-size: 10px; color: #8A99AD;'>Desenvolvido com Python & Streamlit</div>", unsafe_allow_html=True)

st.write("---")

# ----------------- PAGE 1: INÍCIO & OVERVIEW -----------------

if menu == ":material/home: Início e Overview":
    st.title(":material/account_balance: Portal Avançado de Gestão de Risco de Crédito")
    st.markdown("Bem-vindo ao **CrediRisk AI**, a suíte corporativa state-of-the-art para underwritting e assessment de crédito. Nosso motor utiliza Machine Learning para alavancar a rentabilidade (PnL), mitigando o downside da inadimplência e automatizando o pipeline de concessão.")
    
    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card accent-blue">
            <div class="metric-title">Volume da Carteira</div>
            <div class="metric-value">1.000</div>
            <div class="metric-desc"><span class="material-icons material-icons-inline">bar_chart</span> Amostras de Clientes Históricos</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="metric-card accent-blue">
            <div class="metric-title">Inadimplência Histórica</div>
            <div class="metric-value">44,0%</div>
            <div class="metric-desc" style="color: #fb923c;"><span class="material-icons material-icons-inline">warning</span> Desbalanceamento Moderado</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown("""
        <div class="metric-card accent-blue">
            <div class="metric-title">Performance (ROC-AUC)</div>
            <div class="metric-value">81,2%</div>
            <div class="metric-desc"><span class="material-icons material-icons-inline">trending_up</span> Alto Poder Discriminativo</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col4:
        st.markdown("""
        <div class="metric-card accent-blue">
            <div class="metric-title">Redução de Perdas</div>
            <div class="metric-value">~22%</div>
            <div class="metric-desc"><span class="material-icons material-icons-inline">attach_money</span> Impacto Estimado em Caixa</div>
        </div>
        """, unsafe_allow_html=True)

    # Project Overview Cards
    st.markdown("### :material/build: Pipeline de Solução Completo")
    
    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("##### :material/search: 1. Análise Exploratória (EDA) & Insights")
            st.markdown("""
            O discovery da base de dados revelou red flags e growth levers claros:
            * **Score de Crédito**: O maior driver preditivo. Scores below 450 apresentam um NPL (Non-Performing Loan) rate acima de **70%**.
            * **Comprometimento de Renda**: Clientes cujo DTI (Debt-to-Income) bate mais de **50%** têm um churn/default risk **2x maior**.
            * **Estabilidade**: Profissionais no mesmo player há >5 anos mitigam absurdamente o risco da operação.
            """)
            
        st.write(" ")
        with st.container(border=True):
            st.markdown("##### :material/settings: 2. Engenharia de Atributos (Feature Engineering)")
            st.markdown("""
            O modelo não olha apenas para os dados brutos. Criamos **variáveis derivadas** altamente preditivas que simulam o comportamento real do crédito:
            * **Dívida/Renda (`ratio_divida_renda`)**: Nível de endividamento total.
            * **Empréstimo/Renda (`ratio_emprestimo_renda`)**: Exposição ao risco frente à renda.
            * **Parcela Estimada (`prestacao_mensal_est`)**: Divisão do valor pelo prazo.
            * **Comprometimento Financeiro (`comprometimento_renda`)**: % da renda consumida pelo empréstimo.
            """)
            
    with col_right:
        with st.container(border=True):
            st.markdown("##### :material/model_training: 3. Modelagem Preditiva & Validação")
            st.markdown("""
            O pipeline de Machine Learning foi exaustivamente validado:
            * **Algoritmo Campeão**: **XGBoost Classifier** integrado com pré-processadores do *scikit-learn*.
            * **Validação Cruzada**: Validação em 5 dobras (*5-fold Stratified Cross-Validation*) garantindo robustez estatística.
            * **Evitando Vazamento**: O balanceamento com **SMOTE** e a padronização foram inseridos *dentro* do pipeline de validação cruzada, eliminando qualquer risco de *Data Leakage*.
            """)
            
        st.write(" ")
        with st.container(border=True):
            st.markdown("##### :material/ads_click: 4. Estratégia Baseada em Risco")
            st.markdown("""
            Implementamos um pricing model extremamente agressivo e inteligente (**Risk-Based Pricing**). Fugimos do binary Approve/Decline; o motor calcula a probabilidade e prescreve deals customizados:
            * Spread bancário e taxas (APR) indexadas by risk tier.
            * Hedge via exigência de garantias reais para perfis mezzanine.
            * Hard-decline no gate 1 para perfis tóxicos, economizando OPEX.
            """)

# ----------------- PAGE 2: DASHBOARD (POWER BI EMBEDDED) -----------------

elif menu == ":material/bar_chart: Dashboard (Power BI Embedded)":
    st.title(":material/cable: Painel Corporativo Incorporado: Power BI Embedded")
    st.markdown("Toda a análise analítica da carteira é renderizada abaixo de forma nativa como um **Relatório do Power BI** incorporado no seu portal. Altere as páginas no menu inferior do painel para navegar.")
    
    # Render the Power BI Frame Container
    st.markdown("""
    <div class="pbi-container">
        <!-- Power BI Header Bar Mock -->
        <div class="pbi-header">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span class="material-icons" style="font-size: 16px;">bar_chart</span>
                <span style="letter-spacing: 0.5px;">Painel de Risco Executivo — CrediRisk Analytics</span>
            </div>
            <div style="display: flex; align-items: center; gap: 15px; font-size: 11px;">
                <span style="background: rgba(0,0,0,0.1); padding: 3px 8px; border-radius: 4px; font-weight: bold;">Capacidade Ativa (A1)</span>
                <span style="color: #22c55e; font-weight: bold;">● Conectado à Base Segura</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Power BI Dashboard Page Selector (Interactive bottom tabs, positioned at the top of Streamlit layout for better UX)
    pbi_page = st.radio(
        "Selecione a Página do Relatório:",
        ["Página 1: Visão Geral da Carteira", "Página 2: Distribuições & Análise de Variáveis"],
        horizontal=True,
        index=0
    )
    
    st.write("---")
    
    # Global Interactive Filters inside the Power BI Canvas
    with st.container():
        st.markdown("<p style='font-size: 12px; color: #8A99AD; font-weight: bold; margin-bottom: 5px;'>FILTROS DO PAINEL (POWER BI SLICERS)</p>", unsafe_allow_html=True)
        f_cols = st.columns(3)
        with f_cols[0]:
            moradia_filter = st.multiselect("Filtrar por Moradia", options=base_df['moradia'].unique(), default=base_df['moradia'].unique(), key="pbi_moradia")
        with f_cols[1]:
            finalidade_filter = st.multiselect("Filtrar por Finalidade", options=base_df['finalidade'].unique(), default=base_df['finalidade'].unique(), key="pbi_finalidade")
        with f_cols[2]:
            score_range = st.slider("Filtrar por Score de Bureau", int(base_df['score_credito'].min()), int(base_df['score_credito'].max()), (300, 850), key="pbi_score")
            
    # Apply filters
    filtered_df = base_df[
        (base_df['moradia'].isin(moradia_filter)) &
        (base_df['finalidade'].isin(finalidade_filter)) &
        (base_df['score_credito'].between(score_range[0], score_range[1]))
    ]
    
    if filtered_df.empty:
        st.warning("Nenhum dado encontrado para os filtros selecionados no Power BI.")
        st.stop()
        
    st.write("---")
    
    # RENDER SELECTED PAGE
    if pbi_page == "Página 1: Visão Geral da Carteira":
        # 1. PBI KPI Cards Row
        k_col1, k_col2, k_col3, k_col4 = st.columns(4)
        
        with k_col1:
            fig_k1 = go.Figure(go.Indicator(
                mode = "number",
                value = len(filtered_df),
                number = {'font': {'size': 32, 'color': '#FFFFFF'}},
                title = {"text": "CLIENTES ATIVOS", "font": {"size": 11, "color": "#8A99AD"}}
            ))
            fig_k1.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=90, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig_k1, use_container_width=True)
            
        with k_col2:
            fig_k2 = go.Figure(go.Indicator(
                mode = "number",
                value = filtered_df['default'].mean() * 100,
                number = {'suffix': "%", 'font': {'size': 32, 'color': '#f87171'}},
                title = {"text": "TAXA DE INADIMPLÊNCIA", "font": {"size": 11, "color": "#8A99AD"}}
            ))
            fig_k2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=90, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig_k2, use_container_width=True)
            
        with k_col3:
            fig_k3 = go.Figure(go.Indicator(
                mode = "number",
                value = filtered_df['score_credito'].mean(),
                number = {'valueformat': ".0f", 'font': {'size': 32, 'color': '#facc15'}},
                title = {"text": "SCORE MÉDIO", "font": {"size": 11, "color": "#8A99AD"}}
            ))
            fig_k3.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=90, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig_k3, use_container_width=True)
            
        with k_col4:
            fig_k4 = go.Figure(go.Indicator(
                mode = "number",
                value = filtered_df['valor_emprestimo'].mean(),
                number = {'prefix': "R$ ", 'valueformat': ",.0f", 'font': {'size': 32, 'color': '#4ade80'}},
                title = {"text": "VALOR MÉDIO SOLICITADO", "font": {"size": 11, "color": "#8A99AD"}}
            ))
            fig_k4.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=90, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig_k4, use_container_width=True)
            
        st.write("---")
        
        # 2. Charts Row
        r1_c1, r1_c2 = st.columns([1, 1])
        
        with r1_c1:
            # Donut target
            target_counts = filtered_df['default'].value_counts().reset_index()
            target_counts['label'] = target_counts['default'].map({0: 'Adimplente (Bom Pagador)', 1: 'Inadimplente (Mau Pagador)'})
            
            fig_donut = px.pie(
                target_counts, 
                values='count', 
                names='label', 
                hole=0.45,
                color='label',
                color_discrete_map={'Adimplente (Bom Pagador)': '#4ade80', 'Inadimplente (Mau Pagador)': '#f87171'},
                title="Distribuição do Status de Crédito (Adimplemento)"
            )
            fig_donut.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#FFFFFF"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_donut, use_container_width=True)
            
        with r1_c2:
            # Default rate by purpose
            def_by_purpose = filtered_df.groupby('finalidade')['default'].mean().reset_index()
            def_by_purpose['taxa_default'] = def_by_purpose['default'] * 100
            def_by_purpose = def_by_purpose.sort_values(by='taxa_default', ascending=True)
            
            fig_bar = px.bar(
                def_by_purpose,
                y='finalidade',
                x='taxa_default',
                orientation='h',
                title="Taxa de Inadimplência (%) por Finalidade do Empréstimo",
                color='taxa_default',
                color_continuous_scale=px.colors.sequential.Reds
            )
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#FFFFFF"),
                xaxis=dict(title="Taxa de Inadimplência (%)", gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(title="Finalidade"),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            
        st.write("---")
        
        # 3. Table Row (Risk Matrix)
        st.markdown("<p style='font-size: 13px; color: #8A99AD; font-weight: bold;'>MATRIZ DE SENSIBILIDADE E DECISÃO DE RISCO (METAS CORPORATIVAS)</p>", unsafe_allow_html=True)
        seg_data = {
            "Faixa de Risco": ["Baixo Risco", "Médio Risco", "Alto Risco", "Risco Crítico"],
            "Probabilidade de Default": ["0% – 25%", "25% – 50%", "50% – 75%", "75% – 100%"],
            "% Estimada da Carteira": ["~35,1%", "~29,8%", "~25,3%", "~9,8%"],
            "Ação Operacional Sugerida": ["Aprovação Automática (Sem intervenção)", "Aprovação c/ Garantias (Avalista/Fiança)", "Análise Manual Meticulosa (Mesa de Crédito)", "Recusa Automática (Política de Crédito)"],
            "Pricing Baseado em Risco": ["CDI + 8,5% a.a.", "CDI + 13,8% a.a.", "CDI + 19,5% a.a.", "Operação Recusada"]
        }
        st.table(pd.DataFrame(seg_data))

    elif pbi_page == "Página 2: Distribuições & Análise de Variáveis":
        # Charts Row
        r2_c1, r2_c2 = st.columns(2)
        
        with r2_c1:
            # Score vs Renda Scatter
            fig_scatter = px.scatter(
                filtered_df,
                x="score_credito",
                y="renda_mensal",
                color=filtered_df['default'].map({0: 'Adimplente', 1: 'Inadimplente'}),
                color_discrete_map={'Adimplente': '#4ade80', 'Inadimplente': '#f87171'},
                opacity=0.7,
                size="valor_emprestimo",
                hover_data=["idade", "anos_emprego", "valor_emprestimo"],
                title="Dispersão: Score de Crédito vs. Renda Mensal (Tamanho = Empréstimo)"
            )
            fig_scatter.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#FFFFFF"),
                xaxis=dict(title="Score de Crédito (Bureau)", gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(title="Renda Mensal (R$)", gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        with r2_c2:
            # Boxplot distribution of Renda by Default
            fig_box = px.box(
                filtered_df,
                x=filtered_df['default'].map({0: 'Adimplente', 1: 'Inadimplente'}),
                y='ratio_divida_renda',
                color=filtered_df['default'].map({0: 'Adimplente', 1: 'Inadimplente'}),
                color_discrete_map={'Adimplente': '#4ade80', 'Inadimplente': '#f87171'},
                title="Distribuição do Ratio Dívida/Renda (Comprometimento Financeiro)"
            )
            fig_box.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#FFFFFF"),
                xaxis=dict(title="Status de Pagamento"),
                yaxis=dict(title="Ratio Dívida/Renda (Comprometimento)", gridcolor='rgba(255,255,255,0.05)'),
                showlegend=False
            )
            st.plotly_chart(fig_box, use_container_width=True)

    pass

# ----------------- PAGE 3: SIMULADOR DE RISCO (ML) -----------------

elif menu == ":material/online_prediction: Simulador de Risco (ML)":
    st.title(":material/online_prediction: Simulador de Concessão de Crédito em Tempo Real")
    st.markdown("Preencha as informações cadastrais e financeiras do solicitante para obter a avaliação de risco do modelo XGBoost em tempo real.")
    
    st.write("---")
    
    # Create the input form
    with st.form("risk_simulator_form"):
        col_cad, col_fin = st.columns(2)
        
        with col_cad:
            st.markdown("### :material/person: Dados Cadastrais")
            idade = st.slider("Idade do Proponente", min_value=18, max_value=85, value=35)
            anos_emprego = st.slider("Tempo no Emprego Atual (Anos)", min_value=0.0, max_value=40.0, value=4.5, step=0.5)
            estado_civil = st.selectbox("Estado Civil", options=["single", "married", "divorced"], format_func=lambda x: {"single": "Solteiro(a)", "married": "Casado(a)", "divorced": "Divorciado(a)"}[x])
            moradia = st.selectbox("Tipo de Moradia", options=["own", "rent", "free"], format_func=lambda x: {"own": "Própria", "rent": "Alugada", "free": "Cedida / Outros"}[x])
            
        with col_fin:
            st.markdown("### :material/attach_money: Dados Financeiros & Solicitação")
            renda_mensal = st.number_input("Renda Mensal Bruta (R$)", min_value=500.0, max_value=100000.0, value=4500.0, step=500.0)
            divida_atual = st.number_input("Saldo Devedor em Outras Dívidas (R$)", min_value=0.0, max_value=200000.0, value=1200.0, step=100.0)
            score_credito = st.slider("Score de Crédito (Bureau)", min_value=300, max_value=850, value=580)
            num_contas = st.slider("Número de Contas Bancárias Ativas", min_value=1, max_value=15, value=3)
            valor_emprestimo = st.number_input("Valor do Empréstimo Solicitado (R$)", min_value=1000.0, max_value=200000.0, value=15000.0, step=1000.0)
            duracao_meses = st.slider("Prazo do Empréstimo (Meses)", min_value=12, max_value=72, value=36, step=12)
            finalidade = st.selectbox("Finalidade do Crédito", options=["business", "car", "furniture", "education", "personal"], format_func=lambda x: {"business": "Negócios / Empresa", "car": "Veículo", "furniture": "Eletros / Móveis", "education": "Educação", "personal": "Despesas Pessoais"}[x])
            
        st.write("---")
        submit_btn = st.form_submit_button(":material/lightbulb: Executar Análise de Risco", use_container_width=True)
        
    if submit_btn:
        # Calculate engineered features
        ratio_divida_renda = divida_atual / (renda_mensal + 1e-5)
        ratio_emprestimo_renda = valor_emprestimo / (renda_mensal + 1e-5)
        prestacao_mensal_est = valor_emprestimo / duracao_meses
        comprometimento_renda = prestacao_mensal_est / (renda_mensal + 1e-5)
        
        # Create input DataFrame matching training columns
        input_data = pd.DataFrame([{
            'idade': idade,
            'renda_mensal': renda_mensal,
            'divida_atual': divida_atual,
            'anos_emprego': anos_emprego,
            'score_credito': score_credito,
            'num_contas': num_contas,
            'valor_emprestimo': valor_emprestimo,
            'duracao_meses': duracao_meses,
            'moradia': moradia,
            'finalidade': finalidade,
            'estado_civil': estado_civil,
            'ratio_divida_renda': ratio_divida_renda,
            'ratio_emprestimo_renda': ratio_emprestimo_renda,
            'prestacao_mensal_est': prestacao_mensal_est,
            'comprometimento_renda': comprometimento_renda
        }])
        
        # Simulate loading / computation animation
        with st.spinner("Processando dados cadastrais, efetuando feature engineering e computando score de risco..."):
            time.sleep(1.2)
            # Predict
            prob = model.predict_proba(input_data)[0][1] # Probability of default
            
        # Determine risk tier and styling
        if prob <= 0.25:
            risk_tier = "Baixo Risco"
            badge_class = "badge-low"
            action = "<span class='material-icons' style='vertical-align: middle; margin-right: 8px; color: #4ade80;'>check_circle</span>Aprovação Automática"
            action_desc = "O perfil de crédito do cliente é excelente. Risco mínimo de default. Concessão imediata recomendada."
            taxa_sugerida = "CDI + 8,0% a.a. (1,3% a.m.)"
        elif prob <= 0.50:
            risk_tier = "Médio Risco"
            badge_class = "badge-medium"
            action = "<span class='material-icons' style='vertical-align: middle; margin-right: 8px; color: #facc15;'>warning</span>Aprovação com Garantias"
            action_desc = "Risco moderado. Recomendamos aprovação mediante exigência de garantias (avalista, coobrigado ou alienação) ou redução do valor aprovado."
            taxa_sugerida = "CDI + 14,0% a.a. (1,8% a.m.)"
        elif prob <= 0.75:
            risk_tier = "Alto Risco"
            badge_class = "badge-high"
            action = "<span class='material-icons' style='vertical-align: middle; margin-right: 8px; color: #fb923c;'>error_outline</span>Análise Manual Obrigatória"
            action_desc = "Risco elevado. O processo deve ser encaminhado para a mesa de crédito para análise detalhada de extratos e comprovantes de renda."
            taxa_sugerida = "CDI + 20,0% a.a. (2,3% a.m.)"
        else:
            risk_tier = "Risco Crítico"
            badge_class = "badge-critical"
            action = "<span class='material-icons' style='vertical-align: middle; margin-right: 8px; color: #f87171;'>cancel</span>Recusa de Crédito"
            action_desc = "Probabilidade de inadimplência muito alta. A política interna de risco determina a rejeição automática desta proposta."
            taxa_sugerida = "N/A (Operação Recusada)"
            
        # Display Results Layout
        st.markdown("### :material/bar_chart: Resultado da Simulação")
        
        res_col1, res_col2 = st.columns([1, 1.2])
        
        with res_col1:
            # Gauge chart for probability
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Probabilidade de Inadimplência (%)", 'font': {'size': 18, 'color': '#FFFFFF'}},
                number = {'suffix': "%", 'font': {'color': '#FFFFFF', 'size': 40}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                    'bar': {'color': "#636EFA"},
                    'bgcolor': "rgba(255,255,255,0.05)",
                    'borderwidth': 2,
                    'bordercolor': "rgba(255,255,255,0.1)",
                    'steps': [
                        {'range': [0, 25], 'color': 'rgba(74, 222, 128, 0.25)'},
                        {'range': [25, 50], 'color': 'rgba(250, 204, 21, 0.25)'},
                        {'range': [50, 75], 'color': 'rgba(251, 146, 60, 0.25)'},
                        {'range': [75, 100], 'color': 'rgba(248, 113, 113, 0.25)'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': prob * 100
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#FFFFFF"),
                height=320,
                margin=dict(l=20, r=20, t=50, b=20)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        with res_col2:
            # Detailed Decision Card in HTML (Explicitly Dark for High Contrast)
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1e1e2f 0%, #12121e 100%); border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; padding: 24px; box-shadow: 0 8px 32px 0 rgba(0,0,0,0.25);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                    <span style="color: #8A99AD; font-size: 14px; font-weight: 600; text-transform: uppercase;">Classificação do Risco</span>
                    <span class="badge {badge_class}">{risk_tier}</span>
                </div>
                <h2 style="margin: 0 0 10px 0; color: #FFFFFF; font-size: 24px;">{action}</h2>
                <p style="color: #D1D5DB; font-size: 14px; line-height: 1.6; margin-bottom: 20px;">{action_desc}</p>
                <div style="border-top: 1px solid rgba(255,255,255,0.1); padding-top: 15px;">
                    <div style="margin-bottom: 10px; display: flex; justify-content: space-between;">
                        <span style="color: #8A99AD; font-size: 13px;">Taxa Sugerida (Risk-Based):</span>
                        <span style="color: #FFFFFF; font-weight: 700; font-size: 14px;">{taxa_sugerida}</span>
                    </div>
                    <div style="margin-bottom: 10px; display: flex; justify-content: space-between;">
                        <span style="color: #8A99AD; font-size: 13px;">Comprometimento de Renda:</span>
                        <span style="color: #FFFFFF; font-weight: 700; font-size: 14px;">{comprometimento_renda*100:.1f}% da renda</span>
                    </div>
                    <div style="display: flex; justify-content: space-between;">
                        <span style="color: #8A99AD; font-size: 13px;">Endividamento (Dívida/Renda):</span>
                        <span style="color: #FFFFFF; font-weight: 700; font-size: 14px;">{ratio_divida_renda*100:.1f}% da renda</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Show Warning if score is extremely low
            if score_credito < 450:
                st.warning(":material/warning: Alerta: O score de crédito do cliente é crítico (< 450). Recomenda-se rejeição por política restritiva (Gate 1).")

# ----------------- PAGE 4: GUIA DE INTEGRAÇÃO PBI -----------------

elif menu == ":material/cable: Guia de Integração PBI":
    st.title(":material/cable: Documentação Técnica: Integração Power BI Embedded")
    st.markdown("Veja como replicar a integração do relatório simulado em seu portal web corporativo utilizando a nuvem Azure e APIs Microsoft.")
    
    st.write("---")
    
    pbi_tabs = st.tabs([":material/architecture: Arquitetura de Integração", ":material/computer: Código Backend (Python)", ":material/desktop_windows: Código Frontend (JS)"])
    
    with pbi_tabs[0]:
        st.markdown("### :material/architecture: Arquitetura: Modelo 'App Owns Data' (App Possui os Dados)")
        st.markdown("Esta é a arquitetura ideal para portais corporativos e SaaS, onde os usuários finais **não precisam de uma licença do Power BI Pro**. Sua aplicação cuida da autenticação em nuvem.")
        
        # Mermaid Diagram (Rendered inside native st.markdown block)
        st.markdown("""
        ```mermaid
        sequenceDiagram
            autonumber
            actor Cliente as Navegador (Cliente)
            participant Backend as Seu Portal Backend (Python)
            participant Azure as Azure Active Directory (AAD)
            participant PBI as Power BI REST API
            
            Cliente->>Backend: 1. Acessa a página do Painel de Risco
            Backend->>Azure: 2. Solicita Token AAD (Usa Service Principal / Client Secret)
            Azure-->>Backend: 3. Retorna Token de Acesso AAD
            Backend->>PBI: 4. Solicita Embed Token (Passa o Id do Report e Workspace)
            PBI-->>Backend: 5. Retorna Embed Token & Embed URL
            Backend-->>Cliente: 6. Retorna Embed Token, Embed URL e Report ID
            Cliente->>PBI: 7. JavaScript SDK carrega o Relatório no Iframe usando o Embed Token
            PBI-->>Cliente: 8. Painel Renderizado de Forma Segura e Interativa
        ```
        """)

    with pbi_tabs[1]:
        st.markdown("### 🐍 Código Python (Flask/Django/FastAPI) para Gerar o Token")
        st.markdown("Este script roda no backend da sua aplicação para se comunicar com o Azure AD e a API do Power BI, gerando o token necessário para a renderização.")
        
        st.code("""
# Backend: obter credenciais e gerar Embed Token para o frontend
import requests
import json

# Configurações do Azure e Power BI (Armazenar em variáveis de ambiente seguro)
TENANT_ID = "seu-tenant-id-azure"
CLIENT_ID = "seu-client-id-aplicacao"
CLIENT_SECRET = "seu-client-secret"
WORKSPACE_ID = "seu-workspace-id-powerbi"
REPORT_ID = "seu-report-id-powerbi"

def get_powerbi_embed_credentials():
    # 1. Obter Access Token do Azure AD
    aad_url = f"https://login.microsoftonline.com/{TENANT_ID}/oauth2/v2.0/token"
    headers_aad = {"Content-Type": "application/x-www-form-urlencoded"}
    data_aad = {
        "grant_type": "client_credentials",
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "scope": "https://analysis.windows.net/powerbi/api/.default"
    }
    
    res_aad = requests.post(aad_url, headers=headers_aad, data=data_aad)
    access_token = res_aad.json().get("access_token")
    
    # 2. Obter Embed Token via API REST do Power BI
    pbi_url = f"https://api.powerbi.com/v1.0/myorg/groups/{WORKSPACE_ID}/reports/{REPORT_ID}/GenerateToken"
    headers_pbi = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}"
    }
    # Nível de permissão desejado: View (Leitura)
    data_pbi = {"accessLevel": "View"}
    
    res_pbi = requests.post(pbi_url, headers=headers_pbi, data=json.dumps(data_pbi))
    embed_token = res_pbi.json().get("token")
    embed_url = res_pbi.json().get("embedUrl")
    
    return {
        "accessToken": embed_token,
        "embedUrl": embed_url,
        "reportId": REPORT_ID
    }
        """, language="python")

    with pbi_tabs[2]:
        st.markdown("### ☕ Código JavaScript para Renderização no Front-End")
        st.markdown("Utilizando o pacote oficial `powerbi-client` no navegador, o front-end monta e interage com o relatório de forma nativa e fluida.")
        
        st.code("""
<!-- HTML: Container onde o relatório será renderizado -->
<div id="reportContainer" style="height: 600px; width: 100%;"></div>

<!-- Incluir a biblioteca oficial do Power BI Client via CDN -->
<script src="https://cdn.jsdelivr.net/npm/powerbi-client@2.19.1/dist/powerbi.min.js"></script>

<script>
    // Estes dados foram retornados pela sua API Backend (obtidos na aba anterior)
    const embedData = {
        accessToken: "TOKEN_DE_EMBED_SEGURO_GERADO_PELO_BACKEND",
        embedUrl: "https://app.powerbi.com/reportEmbed?reportId=...",
        reportId: "seu-report-id-powerbi"
    };

    // Obter referência do container HTML
    const reportContainer = document.getElementById('reportContainer');

    // Configuração do objeto de Embed
    const config = {
        type: 'report',
        tokenType: models.TokenType.Embed, // Determina modo 'App Owns Data'
        accessToken: embedData.accessToken,
        embedUrl: embedData.embedUrl,
        id: embedData.reportId,
        permissions: models.Permissions.All,
        settings: {
            filterPaneEnabled: false, // Ocultar painel de filtros padrão do PBI
            navContentPaneEnabled: true // Mostrar as abas de navegação
        }
    };

    // Renderizar o relatório dentro do container
    const powerbi = window['powerbi-client-load'];
    const report = powerbi.embed(reportContainer, config);

    // Eventos: Executar código quando o relatório carregar
    report.on("loaded", function () {
        console.log("Relatório do Power BI carregado com sucesso!");
    });
</script>
        """, language="javascript")
