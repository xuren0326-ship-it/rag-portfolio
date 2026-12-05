"""文档加载与切分模块
把 docs/ 目录下的 .txt / .md 文件读入，按段落 + 最大长度切成小块（chunk）。
RAG 的第一步：知识库不能整篇喂给模型，要切块后按需检索。
"""
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str       # 块内容
    source: str     # 来源文件名
    chunk_id: int   # 块编号


def split_text(text: str, max_len: int = 300, overlap: int = 50) -> list[str]:
    """先按空行分段，段落过长再按 max_len 滑窗切分（带 overlap 防止句子被切断丢上下文）"""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for para in paragraphs:
        if len(para) <= max_len:
            chunks.append(para)
        else:
            start = 0
            while start < len(para):
                chunks.append(para[start:start + max_len])
                start += max_len - overlap
    return chunks


def load_documents(doc_dir: str = "docs") -> list[Chunk]:
    """加载目录下所有文本文件并切块"""
    chunks: list[Chunk] = []
    cid = 0
    for path in sorted(Path(doc_dir).glob("*")):
        if path.suffix not in (".txt", ".md"):
            continue
        text = path.read_text(encoding="utf-8")
        for piece in split_text(text):
            chunks.append(Chunk(text=piece, source=path.name, chunk_id=cid))
            cid += 1
    return chunks
