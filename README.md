# RAG-KB — 工程知识库智能检索

基于 Obsidian 个人知识库（生物医药 GMP 工程）构建的 RAG（检索增强生成）应用。

## 这个项目做什么

把你 1,570 篇 Obsidian 笔记变成可以**对话查询**的知识助手。不用翻笔记，直接问问题，AI 先从你的笔记里找到相关内容，再结合回答。

## 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| 文档加载 | LangChain | 从 Obsidian vault 批量读取 .md 文件 |
| 文本分块 | LangChain TextSplitter | 按标题层级 + 语义分割 |
| 向量化 | BGE (BAAI) | 中文语义向量模型，本地运行 |
| 向量数据库 | ChromaDB | 轻量级，本地持久化 |
| 检索 | 语义相似度 | Top-K 检索 + 相似度阈值过滤 |
| 大模型 | OpenAI API / Ollama | 生成最终回答 |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

### 3. 构建知识库索引

```bash
python src/main.py --build
```

### 4. 开始查询

```bash
python src/main.py --query "注射用水系统GMP要求是什么？"
```

## 项目结构

```
rag-kb/
├── src/
│   ├── loader.py          # 从 Obsidian vault 加载文档
│   ├── splitter.py        # 文本分块
│   ├── embedder.py        # 文本向量化
│   ├── retriever.py       # 向量检索
│   └── main.py            # 主入口
├── data/                  # 向量数据库（不上传 Git）
├── config.yaml            # 配置文件
├── .env.example           # 环境变量模板
└── requirements.txt       # Python 依赖
```

## 开发计划

- [x] 项目骨架搭建
- [ ] 文档加载器（支持 Obsidian wiki-link 解析）
- [ ] 文本分块器（中文优化）
- [ ] 向量化 + 索引构建
- [ ] 检索 + LLM 问答
- [ ] Web UI（可选）
- [ ] 支持 PDF 文档

## 注意事项

⚠️ **数据安全**：此仓库只包含代码框架，不包含你的 Obsidian 笔记原文。笔记内容通过 `.env` 中的本地路径读取，不会上传到 GitHub。

## 作者

HP — 工程部工程师，生物医药 GMP 工程背景，往 AI/数字化方向转型中。
