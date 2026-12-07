import unittest

import pandas as pd

from clusterizacao import (
    cluster_documents,
    tokenize_portuguese,
    validate_documents,
)


class TokenizationTests(unittest.TestCase):
    def test_normalizes_accents_and_removes_common_stop_words(self):
        self.assertEqual(
            tokenize_portuguese("Aprenda a programação de dados!"),
            ["aprenda", "programacao", "dados"],
        )


class ClusteringTests(unittest.TestCase):
    def setUp(self):
        self.documents = pd.DataFrame(
            {
                "titulo": ["Python inicial", "Python avancado", "Design web", "CSS visual"],
                "conteudo": [
                    "programacao variaveis funcoes codigo",
                    "programacao objetos funcoes codigo",
                    "interfaces paginas layout cores",
                    "interfaces paginas layout estilos",
                ],
            }
        )

    def test_ward_assigns_requested_number_of_clusters(self):
        result = cluster_documents(self.documents, n_clusters=2)

        self.assertEqual(result.documents["grupo"].nunique(), 2)
        self.assertEqual(result.linkage_matrix.shape, (3, 4))
        self.assertGreaterEqual(result.silhouette, -1.0)
        self.assertLessEqual(result.silhouette, 1.0)

    def test_word2vec_representation_clusters_documents(self):
        result = cluster_documents(
            self.documents, n_clusters=2, representation="word2vec"
        )

        self.assertEqual(result.vectors.shape, (4, 100))
        self.assertEqual(result.documents["grupo"].nunique(), 2)

    def test_rejects_too_few_documents(self):
        with self.assertRaisesRegex(ValueError, "pelo menos 3"):
            validate_documents(self.documents.iloc[:2])

    def test_rejects_invalid_cluster_count(self):
        with self.assertRaisesRegex(ValueError, "numero de grupos"):
            cluster_documents(self.documents, n_clusters=4)


if __name__ == "__main__":
    unittest.main()
