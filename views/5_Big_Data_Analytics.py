import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Page-specific CSS only — global fonts/cards inherited from app.py
st.markdown("""
<style>
    .material-icons-inline { vertical-align: middle; font-size: 16px; margin-right: 4px; }
    .section-header {
        border-bottom: 2px solid rgba(251, 113, 133, 0.3);
        padding-bottom: 8px;
        margin-top: 30px;
        margin-bottom: 20px;
        color: #fb7185;
        font-size: 22px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Minimalist Centered Header (No blue banner, no broken icons)
st.title(":material/database: Big Data Ops")
st.markdown("##### Feature Extraction & Dimensionality Reduction")
st.markdown("Data crunching de arrays multidimensionais em larga escala para mapear clusters latentes e escalar modelos preditivos de alta volumetria.")

with st.container(border=True):
    st.markdown("### Ficha Técnica & Impacto de Negócio (Tech Stack & KPIs)")
    st.markdown("""
    * **Objetivo de Negócio:** Reduzir a dimensionalidade de grandes bases de dados de alta densidade (Big Data), eliminando ruídos e colineariedade para viabilizar o treinamento eficiente de modelos preditivos e descoberta visual de padrões (clusters latentes).
    * **Métricas Chave (KPIs):** Throughput de Amostras, Taxa de Retenção de Variância Acumulada (Capture Rate: 40.3% em 3D), Tempo de Execução.
    * **Algoritmos & Técnicas:** **PCA (Principal Component Analysis)** para redução linear ortogonal e **t-SNE (t-Distributed Stochastic Neighbor Embedding)** para projeção topológica não-linear probabilística.
    * **Tecnologias & Frameworks:** Python, **Scikit-Learn** (decomposição e manifold learning), **Pandas**, **Plotly Express** (visualizações interativas 2D e 3D interativas), **Streamlit Cache (st.cache_data)** para otimização de processamento.
    """)
st.write("---")

@st.cache_data
def load_and_reduce():
    digits = load_digits()
    X = digits.data
    y = digits.target
    
    # PCA para 3D
    pca = PCA(n_components=3)
    pca_res = pca.fit_transform(X)
    
    # TSNE para 2D (mais robusto para clusters)
    tsne = TSNE(n_components=2, random_state=42)
    tsne_res = tsne.fit_transform(X)
    
    df_pca = pd.DataFrame(pca_res, columns=['Componente_Principal_1', 'Componente_Principal_2', 'Componente_Principal_3'])
    df_pca['Digito_Alvo'] = y.astype(str)
    
    df_tsne = pd.DataFrame(tsne_res, columns=['Eixo_TSNE_1', 'Eixo_TSNE_2'])
    df_tsne['Digito_Alvo'] = y.astype(str)
    
    variance = sum(pca.explained_variance_ratio_) * 100
    
    return df_pca, df_tsne, variance, len(X)

with st.spinner("Crunching data (t-SNE & PCA)..."):
    df_pca, df_tsne, var_pca, n_samples = load_and_reduce()

col1, col2 = st.columns(2)
with col1:
    st.info(f":material/query_stats: **Throughput (Amostras):** {n_samples} arrays de alta densidade (64 dimensões)")
with col2:
    st.success(f":material/bolt: **Variance Capture (PCA 3D):** {var_pca:.1f}% retida no modelo")

st.write("---")

tab1, tab2 = st.tabs(["Projeção não-linear (t-SNE 2D)", "Projeção Linear (PCA 3D)"])

with tab1:
    st.markdown("O **t-SNE** é um framework de alta performance para visualização de dados multidimensionais em Big Data. Ele projeta proximidades topológicas em probabilidades 2D, revelando a real estrutura agrupada dos inputs.")
    fig_tsne = px.scatter(
        df_tsne, 
        x="Eixo_TSNE_1", 
        y="Eixo_TSNE_2", 
        color="Digito_Alvo", 
        title="t-SNE Mapping: Agrupamento Estrutural dos Inputs", 
        hover_data=["Digito_Alvo"], 
        labels={"Eixo_TSNE_1": "Eixo Topológico 1", "Eixo_TSNE_2": "Eixo Topológico 2"},
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_tsne.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"), height=600)
    st.plotly_chart(fig_tsne, use_container_width=True)

with tab2:
    st.markdown("O **PCA (Principal Component Analysis)** busca maximizar a variância linear projetada. No gráfico 3D abaixo, navegue pelas dimensões ortogonais para avaliar o nível de separabilidade linear dos clusters.")
    fig_pca = px.scatter_3d(
        df_pca, 
        x='Componente_Principal_1', 
        y='Componente_Principal_2', 
        z='Componente_Principal_3', 
        color='Digito_Alvo', 
        title="PCA 3D: Hyperplane Projection", 
        labels={'Componente_Principal_1': 'CP 1', 'Componente_Principal_2': 'CP 2', 'Componente_Principal_3': 'CP 3'},
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_pca.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"), height=600, scene=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig_pca, use_container_width=True)
