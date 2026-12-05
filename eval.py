"""检索评估脚本：对比 bm25 / vector / hybrid 三种模式的命中率
运行: HF_HUB_OFFLINE=1 ./venv/bin/python eval.py

评估方法：
  - 每道题给定"金标准子串"——正确答案所在文本块必然包含的一段原文。
    不用 chunk_id 做金标准，是因为文档一改切块编号就全变，子串更稳。
  - Hit@k：top-k 检索结果里只要有一个块包含金标准子串就算命中。
    Hit@1 看"第一个就对"，Hit@3 看"前三个里有"（RAG 通常取 top-3 进 prompt，
    所以 Hit@3 更贴近实际问答效果，Hit@1 反映排序质量）。

出题原则：一半题目故意换说法（考语义），一半保留关键词（考精确匹配），
这样才能看出两种检索的互补性，而不是偏袒某一方。
"""
from rag.chunker import load_documents
from rag.retriever import BM25Retriever
from rag.vector_retriever import VectorRetriever
from rag.hybrid_retriever import HybridRetriever

# (问题, 金标准子串)  ~换说法题~
PARAPHRASE = [
    ("AI 张口就来、答案全靠编，怎么治？", "幻觉"),
    ("知识库文档太长塞不进上下文，第一步该怎么处理？", "切分成小块"),
    ("意思相近但用词不同的句子，怎么让机器匹配上？", "高维向量"),
    ("检索出来的结果想再精排一遍，用什么技术？", "rerank"),
    ("不同项目的依赖版本互相打架怎么办？", "版本冲突"),
    ("调外部接口老是卡死等半天，代码上怎么防？", "timeout"),
]
# (问题, 金标准子串)  ~关键词题~
KEYWORD = [
    ("常用的向量数据库有哪些？", "FAISS"),
    ("RAG 是什么？", "Retrieval-Augmented"),
    ("用 requests 发 POST 请求怎么写？", "requests.post"),
    ("response 对象怎么解析 JSON 响应？", ".json()"),
]
QUESTIONS = PARAPHRASE + KEYWORD


def evaluate(retriever, questions, top_k=3):
    hit1 = hit3 = 0
    misses = []
    for q, gold in questions:
        hits = retriever.search(q, top_k=top_k)
        texts = [h.text for h in hits]
        if texts and gold in texts[0]:
            hit1 += 1
        if any(gold in t for t in texts):
            hit3 += 1
        else:
            misses.append((q, gold))
    return hit1, hit3, misses


def main():
    chunks = load_documents("docs")
    print(f"知识库 {len(chunks)} 个文本块，共 {len(QUESTIONS)} 道题"
          f"（换说法题 {len(PARAPHRASE)} / 关键词题 {len(KEYWORD)}）\n")

    bm25 = BM25Retriever(chunks)
    vec = VectorRetriever(chunks)
    retrievers = {
        "bm25": bm25,
        "vector": vec,
        "hybrid": HybridRetriever(bm25, vec),
    }

    n = len(QUESTIONS)
    all_misses = {}
    print(f"{'模式':<8} {'Hit@1':>8} {'Hit@3':>8}")
    print("-" * 28)
    for name, r in retrievers.items():
        h1, h3, misses = evaluate(r, QUESTIONS)
        all_misses[name] = misses
        print(f"{name:<8} {h1:>3}/{n} {h1/n:>4.0%} {h3:>3}/{n} {h3/n:>4.0%}")

    for name, misses in all_misses.items():
        if misses:
            print(f"\n[{name}] top-3 未命中的题：")
            for q, gold in misses:
                print(f"  - {q}  (期望包含: {gold})")


if __name__ == "__main__":
    main()
