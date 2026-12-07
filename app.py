from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA

from carregamento import load_documents
from clusterizacao import cluster_documents, top_terms

DATA_PATH = Path(__file__).parent / "dados" / "trilhas_aprendizagem.json"

st.set_page_config(
    page_title="FromZero | Agrupamento de trilhas",
    page_icon=":books:",
    layout="wide",
)

st.title("FromZero: agrupamento de trilhas de aprendizagem")
st.markdown(
    "Descubra trilhas com conteudo semelhante usando **agrupamento hierarquico "
    "aglomerativo** e o criterio de **Ward**."
)
st.info(
    "A base incluida e demonstrativa: seus textos foram preparados para esta "
    "atividade, nao sao avaliacoes reais de cursos. Envie um JSON para analisar "
    "seus proprios documentos."
)

uploaded_file = st.sidebar.file_uploader(
    "Usar outra base (JSON)",
    type=["json"],
    help="Campos obrigatorios: titulo e conteudo. O JSON deve ser uma lista de objetos.",
)
try:
    if uploaded_file is not None:
        source = load_documents(uploaded_file)
    else:
        with DATA_PATH.open("rb") as default_file:
            source = load_documents(default_file)
except (OSError, UnicodeDecodeError, ValueError) as error:
    st.error(f"Nao foi possivel carregar a base: {error}")
    st.stop()

if len(source) < 3:
    st.error("A base deve conter pelo menos 3 documentos validos.")
    st.stop()

representation_label = st.sidebar.selectbox(
    "Representacao dos textos",
    ["TF-IDF", "Word2Vec"],
    help=(
        "TF-IDF destaca termos caracteristicos; Word2Vec representa cada "
        "documento pela media dos vetores das palavras."
    ),
)
representation = "tfidf" if representation_label == "TF-IDF" else "word2vec"
cluster_count = st.sidebar.slider(
    "Numero de grupos desejado",
    min_value=2,
    max_value=min(8, len(source) - 1),
    value=min(4, len(source) - 1),
)

try:
    result = cluster_documents(source, cluster_count, representation)
except (ValueError, ImportError) as error:
    st.error(f"Nao foi possivel agrupar os documentos: {error}")
    st.stop()

actual_clusters = result.documents["grupo"].nunique()
metric_docs, metric_clusters, metric_silhouette = st.columns(3)
metric_docs.metric("Documentos analisados", len(result.documents))
metric_clusters.metric("Grupos encontrados", actual_clusters)
metric_silhouette.metric("Silhouette (euclidiana)", f"{result.silhouette:.3f}")

with st.expander("Como interpretar a analise"):
    st.markdown(
        """
        1. **Pre-processamento:** normalizacao de caixa e acentos, tokenizacao e
           remocao de palavras funcionais comuns em portugues.
        2. **Representacao:** escolha TF-IDF ou Word2Vec para transformar cada
           titulo e descricao em um vetor numerico.
        3. **Ward:** a cada etapa, une os grupos cuja fusao causa o menor
           aumento da variancia intragrupo; as distancias sao euclidianas.
        4. **Leitura:** ramos que se unem em alturas menores sao mais proximos.
           A silhouette varia de -1 a 1 e resume coesao/separacao, nao prova
           que os grupos sejam categorias corretas.

        **Nota sobre Word2Vec:** o modelo e treinado nesta base. Como a amostra
        e pequena, esses vetores servem para demonstracao, nao como modelo
        semantico geral. Para uma analise de producao, use um corpus maior ou
        vetores pre-treinados compativeis com os textos.
        """
    )

left, right = st.columns(2)

with left:
    st.subheader("Dendrograma de Ward")
    figure, axis = plt.subplots(figsize=(11, 6))
    display_names = [
        title[:28] + ("..." if len(title) > 28 else "")
        for title in result.documents["titulo"]
    ]
    dendrogram(
        result.linkage_matrix,
        labels=display_names,
        leaf_rotation=75,
        leaf_font_size=8,
        ax=axis,
    )
    axis.set_xlabel("Trilhas")
    axis.set_ylabel("Distancia de ligacao (Ward)")
    axis.set_title("Dendrograma — quanto menor a altura, mais semelhantes")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

with right:
    st.subheader("Mapa dos documentos")
    coordinates = PCA(n_components=2, random_state=42).fit_transform(result.vectors)
    map_data = result.documents[["titulo", "grupo"]].copy()
    map_data["Componente 1"] = coordinates[:, 0]
    map_data["Componente 2"] = coordinates[:, 1]
    st.scatter_chart(
        map_data,
        x="Componente 1",
        y="Componente 2",
        color="grupo",
        size=140,
        height=440,
        x_label="Componente principal 1",
        y_label="Componente principal 2",
    )
    st.caption(
        "Projecao PCA em duas dimensoes para visualizacao. A distancia projetada "
        "pode diferir das distancias usadas pelo agrupamento."
    )

st.subheader("Documentos por grupo")
for group_id, group in result.documents.groupby("grupo", sort=True):
    with st.expander(
        f"Grupo {group_id} · {len(group)} documento(s) · "
        f"termos frequentes: {', '.join(top_terms(group['conteudo'])) or '—'}",
        expanded=True,
    ):
        visible_columns = [
            column
            for column in ["titulo", "conteudo", "area_referencia", "grupo"]
            if column in group.columns
        ]
        st.dataframe(
            group[visible_columns].reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

download_data = result.documents.to_json(
    orient="records", force_ascii=False, indent=2
).encode("utf-8")
st.download_button(
    "Baixar resultado em JSON",
    data=download_data,
    file_name="trilhas_agrupadas_fromzero.json",
    mime="application/json",
)
