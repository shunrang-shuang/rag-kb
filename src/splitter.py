"""
文本分块器 — 将长文档切分为适合向量化的短块。

策略:
- 按标题层级分割（##, ###）
- 保持语义完整性
- 块之间有重叠，避免切断上下文
"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChunkSplitter:
    """中文优化的文本分块器。"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50,
                 separators: List[str] = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or [
            "\n## ", "\n### ", "\n\n", "\n", "。", ". "
        ]

    def split(self, documents: List[Document]) -> List[Document]:
        """分块处理。"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
        )

        chunks = splitter.split_documents(documents)
        print(f"文档分块完成: {len(documents)} 篇 -> {len(chunks)} 个块 "
              f"(块大小={self.chunk_size}, 重叠={self.chunk_overlap})")
        return chunks
