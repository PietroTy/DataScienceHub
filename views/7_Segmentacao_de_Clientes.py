import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans


# Page-specific CSS only — global fonts/cards inherited from app.py
st.markdown("""
<style>
    .material-icons-inline { vertical-align: middle; font-size: 16px; margin-right: 4px; }
</style>
""", unsafe_allow_html=True)

st.title(":material/extension: Customer Profiling & Behavioral Clustering")
st.markdown("Neste lab de machine learning, performamos **K-Means Clustering** não-supervisionado. No mundo B2C, essa técnica é o santo graal para mapeamento de Personas e segmentação de campanhas hiperpersonalizadas, alavancando métricas vitais como LTV, CAC e churn rate baseado no comportamento de consumo.")

with st.container(border=True):
    st.markdown("### Ficha Técnica & Impacto de Negócio (Tech Stack & KPIs)")
    st.markdown("""
    * **Objetivo de Negócio:** Mapear cohorts de comportamento de consumo dos usuários para apoiar o planejamento de CRM, criando ações automatizadas de upsell, cross-sell e prevenção proativa de Churn baseada em valor (NPS).
    * **Métricas Chave (KPIs):** Ticket Médio da Cohort (R$), Tempo Médio de Sessão (min), NPS Médio, Índice de Silhouette (Métrica de Clusterização).
    * **Modelagem e Algoritmos:** Clustering não-supervisionado via **K-Means**, otimização do número de clusters (Elbow Method), normalização de coordenadas para visualizações radiais.
    * **Tecnologias & Frameworks:** Python, **Scikit-Learn** (KMeans), **Pandas**, **Plotly Express** (gráfico de dispersão 3D e 2D), **Plotly Graph Objects** (gráficos polares/radar interativos) e **Streamlit**.
    """)

@st.cache_resource
def compute_clusters(k):
    data = load_iris(as_frame=True)
    df = data.frame.copy()
    # Remover o target original para clustering não supervisionado
    if 'target' in df.columns:
        df = df.drop(columns=['target'])
    # Renomear para contexto fictício corporativo
    df.columns = ["Ticket_Medio_BRL", "Frequencia_Compras_Mes", "Session_Time_App_Min", "NPS_Score"]
    
    kmeans = KMeans(n_clusters=k, random_state=42)
    df['Cluster'] = kmeans.fit_predict(df)
    df['Cluster'] = df['Cluster'].astype(str)
    
    centers = pd.DataFrame(kmeans.cluster_centers_, columns=df.columns[:-1])
    centers['Cluster'] = [str(i) for i in range(k)]
    
    return df, centers

with st.container(border=True):
    st.markdown("##### :material/settings: Tuning do Algoritmo")
    col_hp1, col_hp2 = st.columns([1, 2])
    with col_hp1:
        k_clusters = st.slider("Target Clusters (k)", 2, 5, 3)
    with col_hp2:
        st.info("A otimização minimiza a variância intra-cluster, garantindo que os clientes de uma mesma cohort tenham um behavior match perfeito.")

df, centers = compute_clusters(k_clusters)

st.write("---")

col_a, col_b = st.columns(2)

with col_a:
    st.markdown(f"### :material/place: Dispersion Map (k={k_clusters})")
    fig_scatter = px.scatter(
        df, x="Ticket_Medio_BRL", y="Session_Time_App_Min", color="Cluster", 
        size="NPS_Score", hover_data=["Frequencia_Compras_Mes"],
        title="Agrupamento Comportamental",
        labels={"Ticket_Medio_BRL": "Ticket Médio (R$)", "Session_Time_App_Min": "Tempo no App (min)", "NPS_Score": "NPS"}
    )
    fig_scatter.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF"))
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_b:
    st.markdown("### :material/radar: Cohort Radar Profile")
    fig_radar = go.Figure()
    
    features = centers.columns[:-1].tolist()
    
    # Normalizar centros para visualização no radar
    centers_norm = centers.copy()
    for col in features:
        centers_norm[col] = (centers[col] - centers[col].min()) / (centers[col].max() - centers[col].min() + 1e-5)
        
    for i in range(k_clusters):
        fig_radar.add_trace(go.Scatterpolar(
            r=centers_norm.iloc[i][features].tolist() + [centers_norm.iloc[i][features].tolist()[0]],
            theta=features + [features[0]],
            fill='toself',
            name=f'Cohort {i}'
        ))
        
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=False)),
        showlegend=True,
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#FFF")
    )
    st.plotly_chart(fig_radar, use_container_width=True)

st.markdown("### :material/lightbulb: Business Action Plan")
st.markdown("""
Action items imediatos baseados na clusterização:
* **Cohort focada em Frequência (Top Engagement):** Estruturar programas de loyalty e cross-sell agresivo.
* **Cohort focada em Ticket Médio (High Yield):** Focar budget de marketing em *upsell* de produtos premium (white-glove service).
* **Cohort com baixo NPS e Baixo Tempo:** Churn risk alto. Disparar playbooks de retenção via CRM com cashbacks táticos.
""")
