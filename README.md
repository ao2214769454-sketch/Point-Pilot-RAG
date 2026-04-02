# Point-Pilot

操作系统考点查询 RAG 系统，基于混合检索和 LLM 生成回答。

## 功能特性

- **PDF 智能解析** - Layout Analysis 分离文本、表格、标题
- **层级语义分割** - 小粒度检索 + 大粒度上下文
- **混合检索** - 向量检索 + BM25 关键词检索
- **本地 Embedding** - BGE-large-zh-v1.5 模型，无需外部 API
- **LLM 问答** - 基于检索内容生成精准回答
- **CLI 交互** - 命令行界面，支持交互模式

## 系统架构

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   PDF 文档      │ --> │  Layout 分析    │ --> │  层级分割       │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                        │
                                                        v
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   LLM 生成      │ <-- │   混合检索      │ <-- │  向量 + BM25    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

## 项目结构

```
Point-Pilot/
├── src/
│   ├── document/          # 文档处理
│   │   ├── loader.py      # PDF 加载
│   │   ├── layout_analyzer.py  # Layout 分析
│   │   ├── toc_extractor.py    # 目录提取
│   │   └── splitter.py    # 层级分割
│   ├── embedding/         # Embedding 客户端
│   │   └ embedder.py      # 本地服务调用
│   ├── storage/           # 存储层
│   │   ├── vector_store.py    # ChromaDB
│   │   ├── bm25_index.py      # BM25 索引
│   │   └ hybrid_retriever.py  # 混合检索
│   ├── retrieval/         # 检索层
│   │   └ retriever.py     # 检索接口
│   ├── llm/               # LLM 生成
│   │   └ generator.py     # 回答生成
│   ├── cli/               # CLI 界面
│   │   └ interface.py     # 命令行交互
│   ├── config.py          # 配置管理
│   └── main.py            # 入口
├── myEmbedding/           # 本地 Embedding 服务
│   ├── embedding_service.py   # FastAPI 服务
│   └ models/bge-large-zh-v1.5/  # BGE 模型
├── data/
│   ├── pdfs/              # PDF 文档目录
│   └ vector_db/           # 向量数据库
├── .env                   # 配置文件
└── requirements.txt       # 依赖
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境

编辑 `.env` 文件：

```env
# LLM 配置
API_KEY=your-api-key
API_BASE=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini

# Embedding 配置（本地服务）
EMBEDDING_BASE=http://localhost:8081
EMBEDDING_ENDPOINT=/embed
EMBEDDING_DIM=1024

# 检索配置
VECTOR_TOP_K=5
BM25_TOP_K=5
FINAL_TOP_K=10
```

### 3. 启动 Embedding 服务

```bash
cd myEmbedding
python embedding_service.py
```

服务启动在 `http://localhost:8081`，验证服务状态：

```bash
curl http://localhost:8081/health
```

### 4. 导入 PDF 文档

```bash
python -m src.main ingest data/pdfs/your_document.pdf
```

### 5. 查询问题

**单次查询：**
```bash
python -m src.main query "什么是进程调度？"
```

**按章节查询：**
```bash
python -m src.main query "进程调度算法有哪些？" -c "进程管理"
```

**交互模式：**
```bash
python -m src.main interactive
```

## CLI 命令

| 命令 | 说明 | 示例 |
|------|------|------|
| `ingest` | 导入 PDF 文档 | `python -m src.main ingest doc.pdf` |
| `query` | 单次查询 | `python -m src.main query "问题"` |
| `interactive` | 交互模式 | `python -m src.main interactive` |
| `status` | 系统状态 | `python -m src.main status` |
| `clear` | 清空数据 | `python -m src.main clear` |

**交互模式命令：**

| 命令 | 说明 |
|------|------|
| 直接输入问题 | 进行查询 |
| `/chapter 章节名 问题` | 按章节查询 |
| `/help` | 显示帮助 |
| `/quit` 或 `/exit` | 退出 |

## 技术细节

### Embedding 模型

- **模型**: BAAI/bge-large-zh-v1.5
- **维度**: 1024
- **语言**: 中文优化
- **部署**: 本地 FastAPI 服务

### 检索策略

**混合检索** 结合两种方式：

1. **向量检索** - 语义相似度匹配
2. **BM25 检索** - 关键词精确匹配

结果融合后返回 Top-K 文档。

### 层级分割

- **子块** (child): 200 字符，用于精确检索
- **父块** (parent): 1500 字符，提供完整上下文

检索时匹配子块，返回父块内容，兼顾精确性和完整性。

## 依赖说明

| 包 | 用途 |
|---|------|
| langchain | RAG 框架 |
| chromadb | 向量数据库 |
| rank_bm25 | BM25 索引 |
| unstructured | PDF 解析 |
| paddleocr | OCR 表格识别 |
| fastapi | Embedding 服务 |
| sentence-transformers | 模型推理 |
| rich | CLI 界面 |

## 常见问题

**Q: Embedding 服务启动失败？**

确保模型文件存在于 `myEmbedding/models/bge-large-zh-v1.5/`。

**Q: PDF 导入报错？**

检查 `data/pdfs/` 目录是否存在，PDF 文件路径是否正确。

**Q: 检索结果不相关？**

调整 `.env` 中的 `VECTOR_TOP_K` 和 `BM25_TOP_K` 参数。

## License

MIT