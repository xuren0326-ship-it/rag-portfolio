"""BM25 vs 向量检索 对比演示（临时脚本，看完效果可删）
运行: HF_ENDPOINT=https://hf-mirror.com ./venv/bin/python compare_demo.py
"""
from rag.chunker import load_documents
from rag.retriever import BM25Retriever
from rag.vector_retriever import VectorRetriever
from rag.hybrid_retriever import HybridRetriever

# 三类问题：
#   1-2 换了说法（和文档没有共同关键词）→ 考验语义理解
#   3   直接用文档里的关键词           → BM25 的主场
#   4   口语化提问                     → 综合
QUERIES = [
    "大模型一本正经地胡说八道，有什么办法解决？",
    "程序调接口时卡住不动一直等，怎么避免？",
    "常用的向量数据库有哪些？",
    "怎么给每个项目单独装各自的包，互不影响？",
]


def show(name, hits):
    print(f"  [{name}]")
    if not hits:
        print("    (没有命中任何块)")
    for h in hits:
        preview = h.text[:50].replace("\n", " ")
        print(f"    - ({h.source} #{h.chunk_id}) {preview}...")


def main():
    chunks = load_documents("docs")
    print(f"知识库共 {len(chunks)} 个文本块\n")

    print("构建 BM25 索引...")
    bm25 = BM25Retriever(chunks)
    print("加载 BGE 模型并构建 FAISS 索引（首次运行需下载模型）...\n")
    vec = VectorRetriever(chunks)
    hybrid = HybridRetriever(bm25, vec)

    for q in QUERIES:
        print(f"问题: {q}")
        show("BM25 ", bm25.search(q, top_k=2))
        show("向量 ", vec.search(q, top_k=2))
        show("混合 ", hybrid.search(q, top_k=2))
        print()


if __name__ == "__main__":
    main()
