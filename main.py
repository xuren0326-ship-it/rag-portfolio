"""RAG 问答系统入口
流程：加载文档 → 切块 → 建检索索引 → 循环：检索相关块 → 拼进 prompt → LLM 生成答案
运行: python main.py                （交互问答，默认混合检索）
      python main.py --dry          （只测检索，不调 LLM，无需 API key）
      python main.py --mode bm25    （检索模式: bm25 / vector / hybrid，方便对比）
注意: vector / hybrid 模式首次运行会下载 BGE 模型；bm25 模式保持原版轻量行为。
"""
import sys
from rag.chunker import load_documents
from rag.retriever import BM25Retriever
from rag.llm import LLMClient

MODES = ("bm25", "vector", "hybrid")


def build_retriever(mode: str, chunks):
    """按模式构建检索器，三种检索器 search() 接口一致，可互换"""
    if mode == "bm25":
        return BM25Retriever(chunks)
    # 向量模型较重，只在需要时才 import
    from rag.vector_retriever import VectorRetriever
    if mode == "vector":
        return VectorRetriever(chunks)
    from rag.hybrid_retriever import HybridRetriever
    return HybridRetriever(BM25Retriever(chunks), VectorRetriever(chunks))


def parse_mode(argv) -> str:
    if "--mode" in argv:
        try:
            mode = argv[argv.index("--mode") + 1]
        except IndexError:
            sys.exit(f"用法: --mode {'/'.join(MODES)}")
        if mode not in MODES:
            sys.exit(f"未知模式 {mode!r}，可选: {'/'.join(MODES)}")
        return mode
    return "hybrid"


def main():
    dry_run = "--dry" in sys.argv
    mode = parse_mode(sys.argv)

    print("加载知识库...")
    chunks = load_documents("docs")
    print(f"共加载 {len(chunks)} 个文本块")
    print(f"检索模式: {mode}")
    retriever = build_retriever(mode, chunks)
    llm = None if dry_run else LLMClient()

    print("输入问题开始问答（输入 q 退出）\n")
    while True:
        question = input("你: ").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue

        hits = retriever.search(question, top_k=3)
        if not hits:
            print("助手: 知识库里没找到相关内容。\n")
            continue

        print(f"\n[检索到 {len(hits)} 个相关块]")
        for h in hits:
            preview = h.text[:60].replace("\n", " ")
            print(f"  - ({h.source} #{h.chunk_id}) {preview}...")

        if dry_run:
            print("(--dry 模式，跳过 LLM 生成)\n")
            continue

        contexts = [f"[来源: {h.source}]\n{h.text}" for h in hits]
        answer = llm.answer(question, contexts)
        print(f"\n助手: {answer}\n")


if __name__ == "__main__":
    main()
