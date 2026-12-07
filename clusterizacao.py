"""Pipeline de agrupamento hierarquico de textos sobre trilhas de aprendizagem."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

Representation = Literal["tfidf", "word2vec"]

PORTUGUESE_STOP_WORDS = {
    "a", "ao", "aos", "aquela", "aquele", "aqueles", "as", "ate", "com",
    "como", "da", "das", "de", "dela", "dele", "deles", "demais", "do",
    "dos", "e", "ela", "elas", "ele", "eles", "em", "entre", "essa",
    "essas", "esse", "esses", "esta", "estas", "este", "estes", "eu",
    "foi", "for", "ha", "isso", "isto", "ja", "mais", "mas", "mesmo",
    "na", "nas", "nem", "no", "nos", "o", "os", "ou", "para", "pela",
    "pelas", "pelo", "pelos", "por", "qual", "quando", "que", "quem",
    "se", "sem", "ser", "seu", "seus", "sua", "suas", "tambem", "tem",
    "ter", "um", "uma", "umas", "uns", "voce",
}


@dataclass(frozen=True)
class ClusteringResult:
    documents: pd.DataFrame
    vectors: np.ndarray
    linkage_matrix: np.ndarray
    silhouette: float
    representation: Representation


def tokenize_portuguese(text: str) -> list[str]:
    """Normaliza acentos e pontuacao e remove palavras funcionais comuns."""
    normalized = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    tokens = re.findall(r"[a-z0-9]+", without_accents)
    return [token for token in tokens if token not in PORTUGUESE_STOP_WORDS]


def validate_documents(documents: pd.DataFrame) -> pd.DataFrame:
    """Confere o esquema minimo e retorna uma copia com textos utilizaveis."""
    required = {"titulo", "conteudo"}
    missing = required.difference(documents.columns)
    if missing:
        raise ValueError(
            "A base precisa ter os campos obrigatorios: titulo e conteudo. "
            f"Colunas ausentes: {', '.join(sorted(missing))}."
        )

    clean = documents.copy()
    for column in required:
        clean[column] = clean[column].fillna("").astype(str).str.strip()
    clean = clean[(clean["titulo"] != "") & (clean["conteudo"] != "")].copy()
    clean.reset_index(drop=True, inplace=True)

    if len(clean) < 3:
        raise ValueError(
            "Sao necessarios pelo menos 3 documentos com titulo e conteudo."
        )

    return clean


def _document_vectors(
    texts: list[str], representation: Representation
) -> np.ndarray:
    tokenized = [tokenize_portuguese(text) for text in texts]

    empty_docs = [str(index + 1) for index, words in enumerate(tokenized) if not words]
    if empty_docs:
        raise ValueError(
            "Ha documentos sem palavras uteis apos o pre-processamento "
            f"(linhas: {', '.join(empty_docs)}). Acrescente conteudo descritivo."
        )

    if representation == "tfidf":
        vectorizer = TfidfVectorizer(
            tokenizer=tokenize_portuguese,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
        )
        return vectorizer.fit_transform(texts).toarray()

    if representation == "word2vec":
        from gensim.models import Word2Vec

        model = Word2Vec(
            sentences=tokenized,
            vector_size=100,
            window=5,
            min_count=1,
            workers=1,
            seed=42,
            sg=1,
            epochs=100,
        )
        vectors = np.vstack(
            [np.mean([model.wv[word] for word in words], axis=0) for words in tokenized]
        )
        return vectors.astype(float)

    raise ValueError(f"Representacao desconhecida: {representation}.")


def cluster_documents(
    documents: pd.DataFrame,
    n_clusters: int,
    representation: Representation = "tfidf",
) -> ClusteringResult:
    """Vetorializa documentos e agrupa-os com linkage Ward e distancia euclidiana."""
    clean = validate_documents(documents)
    if not 2 <= n_clusters < len(clean):
        raise ValueError(
            f"O numero de grupos deve estar entre 2 e {len(clean) - 1}."
        )

    texts = (clean["titulo"] + ". " + clean["conteudo"]).tolist()
    vectors = _document_vectors(texts, representation)
    tree = linkage(vectors, method="ward", metric="euclidean")
    labels = cut_tree(tree, n_clusters=[n_clusters]).reshape(-1) + 1
    clean["grupo"] = labels.astype(int)

    return ClusteringResult(
        documents=clean,
        vectors=vectors,
        linkage_matrix=tree,
        silhouette=float(silhouette_score(vectors, labels, metric="euclidean")),
        representation=representation,
    )


def top_terms(texts: pd.Series, limit: int = 5) -> list[str]:
    """Retorna as palavras mais frequentes de uma lista de textos."""
    counts = Counter(
        token
        for text in texts
        for token in tokenize_portuguese(str(text))
    )
    return [word for word, _ in counts.most_common(limit)]
