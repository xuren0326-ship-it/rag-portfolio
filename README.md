# 中文 RAG 检索实验

一个 Python 命令行项目：Markdown/TXT 文档切块、中文 BM25、BGE + FAISS 向量检索，以及两路检索结果融合。检索结果带来源文件，可选本地 Ollama 生成答案。

## 快速体验（无 API Key）
在仓库根目录执行：

    python -m venv .venv
    # Linux / WSL: source .venv/bin/activate
    # Windows PowerShell: .\.venv\Scripts\Activate.ps1
    python -m pip install "setuptools<81" jieba rank_bm25 openai
    python main.py --mode bm25 --dry

输入「怎么避免外部接口一直等」，再输入 q 退出。演示语料为本仓库新写的公开示例，不含私人知识库。

## 对比向量与混合检索
安装 requirements.txt 中的依赖，然后运行 python compare_demo.py 或 python eval.py。首次使用向量检索需取得 BGE 模型；评估只比较这份小型示例语料，不代表生产效果。

## 可选生成
先自行启动 Ollama 并准备模型，再运行 python main.py --mode bm25。需要时设 OLLAMA_BASE_URL（例如 http://127.0.0.1:11434/v1）和 OLLAMA_MODEL。默认建议使用本地模型；换外部服务会把检索文本交给该服务，请勿用私人语料测试。
## 演示检索结果

在离线环境用仓库自带的两份示例文档和十道评测题运行 `python eval.py`：

| 检索方式 | Hit@1 | Hit@3 |
| --- | ---: | ---: |
| BM25 | 9/10 | 10/10 |
| 向量 | 8/10 | 10/10 |
| 混合 | 9/10 | 10/10 |

Hit@k 指前 k 条结果中包含预设答案片段。这个小样本只验证三种检索路径可跑通，不代表混合检索一定更准，也未测模型生成质量。
