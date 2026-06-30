"""
检索模块 — 语义检索 + LLM 回答生成。

支持:
- 相似度阈值过滤
- 多轮对话历史（后续扩展）
- OpenAI 兼容 API 调用
"""

from typing import List, Optional

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI


class KnowledgeRetriever:
    """知识检索与问答。"""

    def __init__(self, vectordb: Chroma, llm_model: str = "gpt-3.5-turbo",
                 llm_base_url: Optional[str] = None, temperature: float = 0.1):
        self.vectordb = vectordb
        self.llm = ChatOpenAI(
            model=llm_model,
            base_url=llm_base_url,
            temperature=temperature,
        )

    def search(self, query: str, top_k: int = 5,
               threshold: float = 0.3) -> List[dict]:
        """语义检索，返回最相关的文档块。"""
        results = self.vectordb.similarity_search_with_relevance_scores(
            query, k=top_k
        )

        filtered = []
        for doc, score in results:
            if score >= threshold:
                filtered.append({
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "unknown"),
                    "score": round(score, 4),
                })

        return filtered

    def ask(self, query: str, top_k: int = 5) -> str:
        """检索 + LLM 回答。"""
        # 检索相关文档
        docs = self.search(query, top_k=top_k)

        if not docs:
            return "未在知识库中找到相关内容。"

        # 构建提示词
        context = "\n\n---\n\n".join(
            f"[来源: {d['source']}]\n{d['content']}" for d in docs
        )

        prompt = f"""你是一个生物医药 GMP 工程知识助手。
请根据以下从知识库中检索到的内容回答问题。

如果知识库内容不足以回答，请明确说"根据现有资料无法确定"，不要编造。

知识库内容：
{context}

问题：{query}

回答："""

        response = self.llm.invoke(prompt)
        answer = response.content

        # 附上引用来源
        sources = "\n\n---\n**参考来源：**\n"
        for i, doc in enumerate(docs, 1):
            sources += f"{i}. {doc['source']} (相似度: {doc['score']})\n"

        return answer + sources
