"""检索器：BM25 中文检索（默认） + 可选向量检索。

- BM25：jieba 中文分词 + BM25 打分，纯本地计算，无需联网。
- Vector：调用 Embedding API 将文本向量化，余弦相似度检索，准确率更高。
"""
import math

import jieba

try:
    import numpy as np
except Exception:  # vector 模式需要 numpy
    np = None


def tokenize(text: str):
    return [w for w in jieba.lcut(text.lower()) if w.strip()]


class BM25Index:
    """基于 BM25 的中文检索索引。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = []
        self.doc_tokens = []
        self.doc_freqs = []
        self.idf = {}
        self.avgdl = 0.0

    def build(self, docs):
        self.docs = list(docs)
        self.doc_tokens = [tokenize(d) for d in self.docs]
        df = {}
        self.doc_freqs = []
        for toks in self.doc_tokens:
            freq = {}
            for w in set(toks):
                freq[w] = toks.count(w)
                df[w] = df.get(w, 0) + 1
            self.doc_freqs.append(freq)
        n = max(len(self.doc_tokens), 1)
        self.idf = {w: math.log((n - df[w] + 0.5) / (df[w] + 0.5) + 1.0) for w in df}
        self.avgdl = sum(len(t) for t in self.doc_tokens) / n

    def _score(self, query_tokens, i):
        freq = self.doc_freqs[i]
        dl = len(self.doc_tokens[i])
        score = 0.0
        for w in query_tokens:
            if w not in freq or w not in self.idf:
                continue
            tf = freq[w]
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += self.idf[w] * (tf * (self.k1 + 1)) / denom
        return score

    def retrieve(self, query: str, top_k: int = 3):
        q = tokenize(query)
        scored = sorted(
            ((i, self._score(q, i)) for i in range(len(self.docs))),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(self.docs[i], s) for i, s in scored[:top_k]]


class VectorIndex:
    """基于 Embedding API 的向量检索索引（余弦相似度）。"""

    def __init__(self, embed_fn):
        self.embed_fn = embed_fn
        self.docs = []
        self.matrix = None

    def build(self, docs):
        if np is None:
            raise RuntimeError("vector 模式需要安装 numpy：pip install numpy")
        self.docs = list(docs)
        self.matrix = np.array([self.embed_fn(d) for d in self.docs], dtype="float32")

    def retrieve(self, query: str, top_k: int = 3):
        qv = np.array(self.embed_fn(query), dtype="float32")
        norms = np.linalg.norm(self.matrix, axis=1)
        scores = (self.matrix @ qv) / (norms * np.linalg.norm(qv) + 1e-9)
        idx = np.argsort(-scores)[:top_k]
        return [(self.docs[i], float(scores[i])) for i in idx]
