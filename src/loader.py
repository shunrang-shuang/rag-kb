"""
文档加载器 — 从 Obsidian vault 批量读取 Markdown 文件。

支持:
- 按 glob 模式匹配文件
- 排除指定目录（.obsidian, .trash 等）
- 解析 Obsidian wiki-link [[page]] 为纯文本
- 去除 YAML frontmatter
"""

import glob
import os
import re
from pathlib import Path
from typing import List

from langchain_core.documents import Document


class ObsidianLoader:
    """从 Obsidian vault 加载 Markdown 文档。"""

    def __init__(self, vault_path: str, file_pattern: str = "**/*.md",
                 exclude_dirs: List[str] = None):
        self.vault_path = Path(vault_path)
        self.file_pattern = file_pattern
        self.exclude_dirs = exclude_dirs or [".obsidian", ".trash"]

    def _should_exclude(self, file_path: Path) -> bool:
        """检查文件路径是否在排除目录中。"""
        parts = file_path.relative_to(self.vault_path).parts
        return any(d in parts for d in self.exclude_dirs)

    def _clean_content(self, content: str) -> str:
        """清理 markdown 内容。"""
        # 去掉 YAML frontmatter
        content = re.sub(r'^---\n.*?\n---\n', '', content, flags=re.DOTALL)
        # 简化 wiki-link：[[page]] -> page
        content = re.sub(r'\[\[([^\]|#]+)(?:\|[^\]]+)?(?:\#[^\]]+)?\]\]', r'\1', content)
        return content.strip()

    def load(self) -> List[Document]:
        """加载所有文档。"""
        documents = []
        pattern = str(self.vault_path / self.file_pattern)
        files = glob.glob(pattern, recursive=True)

        for file_path in files:
            path = Path(file_path)
            if self._should_exclude(path):
                continue

            with open(file_path, "r", encoding="utf-8") as f:
                raw = f.read()

            content = self._clean_content(raw)
            if not content:
                continue

            rel_path = path.relative_to(self.vault_path)
            doc = Document(
                page_content=content,
                metadata={
                    "source": str(rel_path),
                    "filename": path.name,
                    "filepath": str(path),
                }
            )
            documents.append(doc)

        print(f"已加载 {len(documents)} 篇文档")
        return documents
