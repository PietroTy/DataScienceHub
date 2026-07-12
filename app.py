import streamlit as st

st.set_page_config(
    page_title="Data Science Hub: BI, Big Data & Machine Learning",
    page_icon="ds_logo.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Display custom DS logo in the sidebar — large size
st.logo("ds_logo.png", size="large")

# Inject global CSS to enforce uniform typography and premium dark theme styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/icon?family=Material+Icons');
    @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24,400,0,0');

    /* Hide the sidebar collapse button */
    [data-testid="collapsedControl"],
    button[kind="header"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebar"] button[data-testid="baseButton-header"] {
        display: none !important;
    }

    /* Force global font-family across all elements, excluding Material Icons */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], [data-testid="stSidebarNav"], .stApp, button, input, select, textarea, p, a, label, li {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    /* Specific heading font styling */
    h1, h2, h3, h4, h5, h6, [data-testid="stHeader"], .stHeading {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px !important;
    }

    /* Ensure custom Material Icons/Symbols classes maintain their correct fonts */
    .material-icons, .material-icons-inline {
        font-family: 'Material Icons' !important;
    }
    .material-symbols-outlined {
        font-family: 'Material Symbols Outlined' !important;
    }

    /* Premium dark sidebar design */
    [data-testid="stSidebar"] {
        background-color: #0c0c14 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
    }

    /* Highlight active navigation items */
    [data-testid="stSidebarNav"] a[aria-current="page"] {
        background-color: rgba(255, 255, 255, 0.05) !important;
        font-weight: 600 !important;
        border-left: 3px solid #3b82f6 !important;
    }

    /* Ensure widget text matches global fonts */
    .stWidget, .stSelectbox, .stSlider, .stRadio, .stButton, div[data-baseweb="select"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    /* =========================================================================
       UNIFIED CORE DESIGN SYSTEM (GLASSMORPHIC PREMIUM CARDS & ACCENTS)
       ========================================================================= */

    /* Core Card Structure */
    .metric-card, .kpi-card, .stat-card, .ml-panel, .premium-card, .project-card {
        background: linear-gradient(135deg, #1e1e2f 0%, #12121e 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3) !important;
        backdrop-filter: blur(10px) !important;
        -webkit-backdrop-filter: blur(10px) !important;
        transition: transform 0.3s cubic-bezier(0.25, 0.8, 0.25, 1), border-color 0.3s ease, box-shadow 0.3s ease !important;
        margin-bottom: 20px !important;
        display: flex;
        flex-direction: column;
    }
    
    /* Hover Glow Effect */
    .metric-card:hover, .kpi-card:hover, .stat-card:hover, .ml-panel:hover, .premium-card:hover, .project-card:hover {
        transform: translateY(-5px) !important;
        border-color: rgba(255, 255, 255, 0.2) !important;
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4) !important;
    }

    /* Title of Cards */
    .metric-title, .kpi-title, .stat-title {
        color: #8A99AD !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
        margin-bottom: 8px !important;
    }

    /* Value of Cards */
    .metric-value, .kpi-val, .stat-val, .metric-val {
        font-size: 32px !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
        background: linear-gradient(45deg, #FFFFFF, #A3B8CC) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* Description or small labels */
    .metric-desc, .kpi-desc {
        color: #A3B8CC !important;
        font-size: 12px !important;
        margin-top: 6px !important;
    }

    /* -------------------------- THEMATIC ACCENT SYSTEM -------------------------- */

    /* 1. Tech Blue (Credit Risk / etc.) */
    .accent-blue, .card-credito {
        border-top: 3px solid #3b82f6 !important;
    }
    .accent-blue:hover, .card-credito:hover {
        border-color: #3b82f6 !important;
        box-shadow: 0 12px 40px 0 rgba(59, 130, 246, 0.25) !important;
    }
    .accent-blue .metric-value, .accent-blue .kpi-val, .accent-blue .stat-val, .card-credito .metric-value {
        background: linear-gradient(45deg, #FFFFFF, #60a5fa) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* 2. Emerald Green (Growth & Marketing / etc.) */
    .accent-green, .card-bank {
        border-top: 3px solid #10b981 !important;
    }
    .accent-green:hover, .card-bank:hover {
        border-color: #10b981 !important;
        box-shadow: 0 12px 40px 0 rgba(16, 185, 129, 0.25) !important;
    }
    .accent-green .metric-value, .accent-green .kpi-val, .accent-green .stat-val, .card-bank .metric-value {
        background: linear-gradient(45deg, #FFFFFF, #34d399) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* 3. Indigo/Purple (Executive BI / etc.) */
    .accent-purple, .card-bi {
        border-top: 3px solid #8b5cf6 !important;
    }
    .accent-purple:hover, .card-bi:hover {
        border-color: #8b5cf6 !important;
        box-shadow: 0 12px 40px 0 rgba(139, 92, 246, 0.25) !important;
    }
    .accent-purple .metric-value, .accent-purple .kpi-val, .accent-purple .stat-val, .card-bi .metric-value {
        background: linear-gradient(45deg, #FFFFFF, #a78bfa) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* 4. Teal/Cyan (Estatística e Risco / etc.) */
    .accent-cyan, .card-estatistica {
        border-top: 3px solid #06b6d4 !important;
    }
    .accent-cyan:hover, .card-estatistica:hover {
        border-color: #06b6d4 !important;
        box-shadow: 0 12px 40px 0 rgba(6, 182, 212, 0.25) !important;
    }
    .accent-cyan .metric-value, .accent-cyan .kpi-val, .accent-cyan .stat-val, .card-estatistica .metric-value {
        background: linear-gradient(45deg, #FFFFFF, #22d3ee) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* 5. Rose Pink (Big Data Ops / etc.) */
    .accent-pink, .card-bigdata {
        border-top: 3px solid #fb7185 !important;
    }
    .accent-pink:hover, .card-bigdata:hover {
        border-color: #fb7185 !important;
        box-shadow: 0 12px 40px 0 rgba(251, 113, 133, 0.25) !important;
    }
    .accent-pink .metric-value, .accent-pink .kpi-val, .accent-pink .stat-val, .card-bigdata .metric-value {
        background: linear-gradient(45deg, #FFFFFF, #fbcfe8) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* 6. Coral Orange (Predictive Health / ML / etc.) */
    .accent-orange, .card-ml {
        border-top: 3px solid #f97316 !important;
    }
    .accent-orange:hover, .card-ml:hover {
        border-color: #f97316 !important;
        box-shadow: 0 12px 40px 0 rgba(249, 115, 22, 0.25) !important;
    }
    .accent-orange .metric-value, .accent-orange .kpi-val, .accent-orange .stat-val, .card-ml .metric-value {
        background: linear-gradient(45deg, #FFFFFF, #ffedd5) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* 7. Violet Lavender (Customer Profiling / etc.) */
    .accent-violet, .card-segmentacao {
        border-top: 3px solid #a855f7 !important;
    }
    .accent-violet:hover, .card-segmentacao:hover {
        border-color: #a855f7 !important;
        box-shadow: 0 12px 40px 0 rgba(168, 85, 247, 0.25) !important;
    }
    .accent-violet .metric-value, .accent-violet .kpi-val, .accent-violet .stat-val, .card-segmentacao .metric-value {
        background: linear-gradient(45deg, #FFFFFF, #e9d5ff) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* =========================================================================
       SIDEBAR LOGO — centered with padding
       ========================================================================= */

    /* Center the header container */
    [data-testid="stSidebarHeader"] {
        padding: 1.5rem 1rem 1.2rem 1rem !important;
        min-height: 110px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        overflow: visible !important;
        width: 100% !important;
    }

    /* Center and size the logo image */
    [data-testid="stSidebarHeader"] img {
        width: 70% !important;
        max-width: 170px !important;
        min-width: 100px !important;
        height: auto !important;
        object-fit: contain !important;
        display: block !important;
        margin: 0 auto !important;
        padding: 0.5rem !important;
    }

    /* =========================================================================
       FORCE DARK BACKGROUND GLOBALLY
       ========================================================================= */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
    [data-testid="stMainBlockContainer"], .block-container,
    [data-testid="stVerticalBlock"] {
        background-color: #0c0c14 !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ----------------- Navigation Setup -----------------
home = st.Page("views/home.py", title="Hub Central", default=True)

# Projetos Principais
credito = st.Page("views/1_Credito.py", title="Credit Risk AI")
bank = st.Page("views/2_Bank_Marketing.py", title="Growth & Marketing")

# Laboratórios Analytics
bi = st.Page("views/3_Business_Intelligence.py", title="Executive BI")
estatistica = st.Page("views/4_Estatistica_Aplicada.py", title="Estatística e Risco")
big_data = st.Page("views/5_Big_Data_Analytics.py", title="Big Data Ops")
ml = st.Page("views/6_Machine_Learning_Preditivo.py", title="Predictive Health")
segmentacao = st.Page("views/7_Segmentacao_de_Clientes.py", title="Customer Profiling")

# Router
pg = st.navigation({
    "Visão Geral": [home],
    "Projetos Core": [credito, bank],
    "Laboratórios Analíticos": [bi, estatistica, big_data, ml, segmentacao]
})

pg.run()
