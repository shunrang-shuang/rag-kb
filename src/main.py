"""
RAG-KB 主入口 — 工程知识库智能检索。

用法:
    python src/main.py --build          # 构建索引
    python src/main.py --query "问题"   # 查询
    python src/main.py --search "关键词" # 纯检索（不用LLM）
"""

import argparse
import os
import sys

import yaml
from dotenv import load_dotenv

from loader import ObsidianLoader
from splitter import ChunkSplitter
from embedder import VectorStore
from retriever import KnowledgeRetriever

load_dotenv()


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build(config: dict):
    """构建知识库索引。"""
    vault = config["vault"]
    chunking = config["chunking"]
    embedding = config["embedding"]

    vault_path = os.getenv("OBSIDIAN_VAULT_PATH", vault["path"])
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    model_name = os.getenv("EMBEDDING_MODEL", embedding["model"])

    print(f"知识库路径: {vault_path}")
    print(f"索引存放: {persist_dir}")
    print(f"嵌入模型: {model_name}")
    print("-" * 50)

    # 1. 加载文档
    loader = ObsidianLoader(
        vault_path=vault_path,
        file_pattern=vault["file_pattern"],
        exclude_dirs=vault.get("exclude_dirs", []),
    )
    documents = loader.load()

    if not documents:
        print("错误: 未找到任何文档，请检查 OBSIDIAN_VAULT_PATH 配置")
        sys.exit(1)

    # 2. 文本分块
    splitter = ChunkSplitter(
        chunk_size=chunking["chunk_size"],
        chunk_overlap=chunking["chunk_overlap"],
        separators=chunking["separators"],
    )
    chunks = splitter.split(documents)

    # 3. 向量化 + 存库
    vector_store = VectorStore(
        persist_dir=persist_dir,
        model_name=model_name,
        device=embedding["device"],
    )
    vector_store.build_index(chunks)

    print("\n索引构建完成！")


def query(config: dict, question: str):
    """检索 + AI 问答。"""
    embedding = config["embedding"]
    retrieval = config["retrieval"]
    llm_config = config["llm"]

    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    model_name = os.getenv("EMBEDDING_MODEL", embedding["model"])

    # 加载索引
    vector_store = VectorStore(
        persist_dir=persist_dir,
        model_name=model_name,
        device=embedding["device"],
    )
    vectordb = vector_store.load_index()

    # 检索 + 问答
    retriever = KnowledgeRetriever(
        vectordb=vectordb,
        llm_model=llm_config["model"],
        temperature=llm_config["temperature"],
    )

    answer = retriever.ask(
        question,
        top_k=retrieval["top_k"],
    )
    print(f"\n{'='*60}")
    print(answer)
    print(f"{'='*60}")


def search(config: dict, keyword: str):
    """纯检索，不用 LLM。"""
    embedding = config["embedding"]
    retrieval = config["retrieval"]

    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    model_name = os.getenv("EMBEDDING_MODEL", embedding["model"])

    vector_store = VectorStore(
        persist_dir=persist_dir,
        model_name=model_name,
        device=embedding["device"],
    )
    vectordb = vector_store.load_index()
    retriever = KnowledgeRetriever(vectordb=vectordb)

    results = retriever.search(
        keyword,
        top_k=retrieval["top_k"],
        threshold=retrieval["similarity_threshold"],
    )

    print(f"\n检索: '{keyword}'")
    print("-" * 50)
    for i, doc in enumerate(results, 1):
        print(f"\n[{i}] {doc['source']} (相似度: {doc['score']})")
        print(f"    {doc['content'][:200]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG-KB 工程知识库智能检索")
    parser.add_argument("--build", action="store_true", help="构建知识库索引")
    parser.add_argument("--query", type=str, help="提问（使用 LLM 生成回答）")
    parser.add_argument("--search", type=str, help="纯检索（列出相关文档块）")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")

    args = parser.parse_args()
    config = load_config(args.config)

    if args.build:
        build(config)
    elif args.query:
        query(config, args.query)
    elif args.search:
        search(config, args.search)
    else:
        parser.print_help()
