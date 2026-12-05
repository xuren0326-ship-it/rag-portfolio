"""混合检索模块：BM25 + 向量检索 的 RRF 融合
两路检索互补：BM25 擅长精确关键词（专有名词、命令、缩写），
向量检索擅长语义匹配（换个说法也能找到）。混合后取长补短。

融合方式选 RRF（Reciprocal Rank Fusion，倒数排名融合）而不是分数加权：
  - BM25 分数无上界、向量余弦在 [-1,1]，两者量纲不同，直接加权
    需要先归一化 + 调权重系数，语料一变权重就得重调
  - RRF 只用"排名"不用"分数"：score = Σ 1/(k + rank)，天然免疫
    量纲问题，零参数可调也能工作，是工业界混合检索的默认做法
    （Elasticsearch、Azure AI Search 的 hybrid 模式都用它）
  - k=60 是原论文推荐的经验值：k 越大，头部排名的优势越平缓
"""
from .chunker import Chunk


class HybridRetriever:
    def __init__(self, bm25, vector, rrf_k: int = 60, candidate_k: int = 10):
        """bm25/vector: 已构建好的两个检索器（只依赖它们的 search 接口）
        candidate_k: 每路先各取多少候选再融合，取大一点召回更全
        """
        self.bm25 = bm25
        self.vector = vector
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        rrf_scores: dict[int, float] = {}   # chunk_id -> 累计 RRF 分
        seen: dict[int, Chunk] = {}

        for hits in (
            self.bm25.search(query, top_k=self.candidate_k),
            self.vector.search(query, top_k=self.candidate_k),
        ):
            for rank, chunk in enumerate(hits):
                rrf_scores[chunk.chunk_id] = (
                    rrf_scores.get(chunk.chunk_id, 0.0)
                    + 1.0 / (self.rrf_k + rank + 1)
                )
                seen[chunk.chunk_id] = chunk

        ranked = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        return [seen[cid] for cid in ranked[:top_k]]
