import streamlit as st

st.markdown("""
<style>
    .hero-container {
        padding: 3rem 1rem;
        background: linear-gradient(135deg, #1e1e2f 0%, #12121e 100%);
        border-radius: 20px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        margin-bottom: 2rem;
        border: 1px solid rgba(255,255,255,0.05);
        text-align: center;
    }
    .hero-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(45deg, #3b82f6, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .hero-subtitle {
        font-size: 1.2rem;
        color: #8A99AD;
        max-width: 800px;
        margin: 0 auto;
        line-height: 1.6;
    }
    .tag {
        display: inline-block;
        padding: 4px 10px;
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 20px;
        font-size: 11px;
        color: #A3B8CC;
        margin-right: 5px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-container">
    <div class="hero-title">Data Science Hub: BI, Big Data & Machine Learning</div>
    <div class="hero-subtitle">
        Bem-vindo ao Data Science Hub. Aqui você encontra um pipeline robusto de soluções escaláveis em 
        Business Intelligence, Big Data e Machine Learning, focadas em agregar valor ao core business, mitigação de risco e otimização de resultados.
    </div>
</div>
""", unsafe_allow_html=True)

st.write("---")
st.markdown("## :material/emoji_events: High-Impact Projects")
st.write(" ")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="project-card card-credito">
        <h3 style="color: #60a5fa;"><span class="material-icons material-icons-inline">account_balance</span>Credit Risk Modeling</h3>
        <div>
            <span class="tag">Machine Learning</span>
            <span class="tag">XGBoost</span>
            <span class="tag">Fintech Solutions</span>
        </div>
        <p><b>Algoritmo state-of-the-art para assessment e underwriting de crédito.</b></p>
        <p>Estruturamos um modelo robusto com validação cruzada para garantir um PnL saudável. Entrega de Risk-Based Pricing com dashboard executivo para acompanhamento do NPL (Non-Performing Loans) e gestão da carteira.</p>
        <p style="color: #60a5fa; margin-top: auto;"><span class="material-icons material-icons-inline">account_balance</span><b>Acesse no menu lateral: Credit Risk AI</b></p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="project-card card-bank">
        <h3 style="color: #34d399;"><span class="material-icons material-icons-inline">trending_up</span>Growth & Marketing Analytics</h3>
        <div>
            <span class="tag">Propensity Models</span>
            <span class="tag">Marketing B2C</span>
            <span class="tag">CAC Optimization</span>
        </div>
        <p><b>Maximização de conversão em leads B2C visando alto ROI.</b></p>
        <p>Framework preditivo com Random Forest. Foco no desenvolvimento de matriz de propensão de compra: atuando nos 20% melhores leads, destravamos 65.6% do target market potencial, com lift brutal na conversão.</p>
        <p style="color: #34d399; margin-top: auto;"><span class="material-icons material-icons-inline">trending_up</span><b>Acesse no menu lateral: Growth & Marketing</b></p>
    </div>
    """, unsafe_allow_html=True)

st.write("---")
st.markdown("## :material/science: Advanced Analytics & Insights Labs")
st.write(" ")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="project-card card-bi">
        <h3 style="color: #a78bfa;"><span class="material-icons material-icons-inline">bar_chart</span>Executive BI</h3>
        <div><span class="tag">Dashboards</span><span class="tag">Data Viz</span></div>
        <p><b>Otimização de Portfólio.</b> Tracking de KPIs core e drill-down em tempo real para suportar o decision-making no board.</p>
        <p style="color: #a78bfa; margin-top: auto;"><span class="material-icons material-icons-inline">bar_chart</span><b>Executive BI</b></p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="project-card card-estatistica">
        <h3 style="color: #22d3ee;"><span class="material-icons material-icons-inline">trending_down</span>Risk Modeling Lab</h3>
        <div><span class="tag">A/B Testing Bias</span><span class="tag">Inferência</span></div>
        <p><b>Análise avançada de correlações clínicas.</b> Insights data-driven para mitigar exposições e projetar outcomes.</p>
        <p style="color: #22d3ee; margin-top: auto;"><span class="material-icons material-icons-inline">trending_down</span><b>Estatística e Risco</b></p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="project-card card-bigdata">
        <h3 style="color: #fbcfe8;"><span class="material-icons material-icons-inline">storage</span>Big Data Ops</h3>
        <div><span class="tag">Dimensionality Reduction</span><span class="tag">Scalability</span></div>
        <p><b>Processamento em escala.</b> Engenharia reversa de alta complexidade (PCA/t-SNE) para extrair o real alpha dos dados.</p>
        <p style="color: #fbcfe8; margin-top: auto;"><span class="material-icons material-icons-inline">storage</span><b>Big Data Ops</b></p>
    </div>
    """, unsafe_allow_html=True)

st.write(" ")
c4, c5 = st.columns([1, 1])

with c4:
    st.markdown("""
    <div class="project-card card-ml">
        <h3 style="color: #fb923c;"><span class="material-icons material-icons-inline">model_training</span>Predictive Health</h3>
        <div><span class="tag">Random Forest</span><span class="tag">Classification</span></div>
        <p><b>Sistema de Suporte a Decisão (DSS).</b> Foco massivo em precision/recall tradeoff para blindar operações against falsos negativos severos.</p>
        <p style="color: #fb923c; margin-top: auto;"><span class="material-icons material-icons-inline">model_training</span><b>Predictive Health</b></p>
    </div>
    """, unsafe_allow_html=True)

with c5:
    st.markdown("""
    <div class="project-card card-segmentacao">
        <h3 style="color: #c084fc;"><span class="material-icons material-icons-inline">extension</span>Customer Profiling</h3>
        <div><span class="tag">K-Means</span><span class="tag">Persona Mapping</span></div>
        <p><b>Descoberta de clusters latentes.</b> Mapeamento de perfis de engajamento para estruturar ações de upsell, cross-sell e prevenção de churn.</p>
        <p style="color: #c084fc; margin-top: auto;"><span class="material-icons material-icons-inline">extension</span><b>Customer Profiling</b></p>
    </div>
    """, unsafe_allow_html=True)
