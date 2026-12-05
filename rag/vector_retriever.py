"""向量检索模块：BGE 中文 embedding + FAISS
与 BM25 的关键词匹配不同，向量检索先把文本编码成语义向量，
问题和文本块即使没有共同词汇、只要意思相近也能匹配上（如"胡说八道"↔"幻觉"）。

模型选择 BAAI/bge-small-zh-v1.5：
  - 免费开源，本地 CPU 可跑（约 95MB，512 维），无需 GPU 和 API key
  - 中文检索效果在同体量模型里属第一梯队（C-MTEB 榜单）
  - v1.5 版相似度分布更均匀，适合后续做混合检索的分数融合

首次运行会自动下载模型，国内网络可先设置：
  export HF_ENDPOINT=https://hf-mirror.com
"""
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from .chunker import Chunk

# BGE 中文模型官方建议：短查询检索长文档时，给查询加上这句指令前缀，
# 可以让"问题"和"陈述句文档"在向量空间里对齐（文档本身不用加）
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class VectorRetriever:
    def __init__(self, chunks: list[Chunk], model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        # normalize 后向量模长为 1，内积 = 余弦相似度，分数落在 [-1, 1]
        embeddings = self.model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        # 知识库规模小，用暴力内积索引（精确检索）即可；
        # 百万级以上再考虑 IVF/HNSW 等近似索引
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        """返回与问题语义最相近的 top_k 个文本块（接口与 BM25Retriever 一致）"""
        return [c for c, _ in self.search_with_scores(query, top_k)]

    def search_with_scores(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """带余弦相似度分数的检索，供混合检索融合时使用"""
        q_emb = self.model.encode(
            [QUERY_INSTRUCTION + query],
            normalize_embeddings=True,
        ).astype(np.float32)
        scores, indices = self.index.search(q_emb, min(top_k, len(self.chunks)))
        return [
            (self.chunks[i], float(s))
            for i, s in zip(indices[0], scores[0])
            if i != -1
        ]
