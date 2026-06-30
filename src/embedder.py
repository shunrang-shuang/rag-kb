"""
向量化模块 — 将文本块转为语义向量，存入 ChromaDB。

默认使用 BGE 中文嵌入模型（本地运行，无需联网）。
"""

import os
from typing import List

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


class VectorStore:
    """向量存储与索引管理。"""

    def __init__(self, persist_dir: str, model_name: str,
                 device: str = "cpu"):
        self.persist_dir = persist_dir
        self.model_name = model_name

        # 初始化嵌入模型
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )

        # 确保目录存在
        os.makedirs(persist_dir, exist_ok=True)

        # 初始化 ChromaDB 客户端
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

    def build_index(self, documents: List[Document],
                    collection_name: str = "gmp_knowledge"):
        """构建向量索引。"""
        # 删除旧集合（如果存在）
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass

        vectordb = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name=collection_name,
        )

        print(f"索引构建完成: {len(documents)} 个块 -> ChromaDB")
        return vectordb

    def load_index(self, collection_name: str = "gmp_knowledge"):
        """加载已有索引。"""
        vectordb = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings,
            collection_name=collection_name,
        )
        print(f"已加载索引: {vectordb._collection.count()} 个向量")
        return vectordb
