import unittest

import numpy as np

from retriever import KR


class KnowledgeRetrievalTest(unittest.TestCase):
    def test_request_more_neighbors_than_index_size(self):
        embeddings = np.arange(16, dtype=np.float32).reshape(-1, 1)
        retriever = KR(list(range(16)), embeddings)
        self.assertEqual(retriever.searcher_name, "FAISS")
        results = retriever.knowledge_retrieval_embedding(embeddings[0], 20)
        self.assertEqual([r["sentence_key"] for r in results], list(range(16)))

    def test_smaller_request_preserves_order(self):
        embeddings = np.arange(16, dtype=np.float32).reshape(-1, 1)
        retriever = KR(list(range(16)), embeddings)
        results = retriever.knowledge_retrieval_embedding(embeddings[0], 3)
        self.assertEqual([r["sentence_key"] for r in results], [0, 1, 2])
