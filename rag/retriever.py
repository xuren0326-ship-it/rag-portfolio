"""检索模块：BM25 算法 + jieba 中文分词
BM25 是经典的关键词检索算法，不需要 GPU 和向量模型，轻量但效果不错。
进阶版可以换成向量检索（embedding + FAISS），接口保持不变即可。
"""
import jieba
from rank_bm25 import BM25Okapi
from .chunker import Chunk


def tokenize(text: str) -> list[str]:
    """中文分词（英文会自然按词切开）"""
    return [t for t in jieba.lcut(text) if t.strip()]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        """返回与问题最相关的 top_k 个文本块"""
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[:top_k] if scores[i] > 0]
