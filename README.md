# ERP沙盘竞赛 · 规则智能问答助手（RAG）

面向高校「企业经营沙盘模拟竞赛」学员的 **规则/财务即时问答 AI 助手**。
基于开源 RAG（Retrieval-Augmented Generation）架构设计与实现，参考 Langchain-Chatchat 的"文档加载 → 切分 → 向量化 → 检索 → LLM 生成"流程。

## 项目定位

- **给谁用**：企业经营沙盘模拟竞赛（如"新道杯"）的备赛学员与教练
- **解决什么**：竞赛规则多、财务核算复杂，学员备赛时反复向教练问规则、查规则效率低
- **怎么解决**：把竞赛规则 + 财务核算规则整理成知识库，学员用自然语言提问，AI 秒级回答并**附引用来源**，减少教练重复答疑

## 核心架构

```
知识库文档 (data/knowledge_base.md)
        │  ① 加载 & 切分（按标题分块）
        ▼
   构建检索索引（默认 BM25 中文分词；可切换向量检索）
        │  ② 用户提问
        ▼
   检索 Top-K 相关片段 ──► 拼装上下文 + Prompt ──► ③ 大模型生成回答（附来源）
```

对应 Langchain-Chatchat / 主流 RAG 的通用流程：`Retriever（BM25/向量） + Generator（LLM）`。

## 技术栈

| 模块 | 技术 |
|---|---|
| 检索 | BM25（jieba 中文分词）为主，可选 Embedding 向量检索（余弦相似度） |
| 生成 | 大模型 Chat Completions API（OpenAI 兼容：DeepSeek / 智谱 / 火山方舟等，可配置） |
| 服务 | FastAPI（REST API）+ Streamlit（Web 界面）+ CLI |
| 语言 | Python 3.9+ |

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置模型（复制并修改）
#    Windows: copy .env.example .env
#    Linux/macOS: cp .env.example .env

# 3. 构建知识库索引
python scripts/build_index.py

# 4. 三种使用方式任选
python cli.py "破产的判定条件是什么？"        # 命令行
python -m src.server                            # FastAPI，访问 http://127.0.0.1:8000/docs
streamlit run app.py                            # Web 界面
```

## 环境变量（.env）

| 变量 | 说明 | 默认 |
|---|---|---|
| `LLM_BASE_URL` | 大模型 API 地址（OpenAI 兼容） | `https://api.deepseek.com/v1` |
| `LLM_API_KEY` | API Key | 必填 |
| `LLM_MODEL` | 模型名 | `deepseek-chat` |
| `RETRIEVAL_MODE` | 检索方式：`bm25` / `vector` | `bm25` |
| `EMBEDDING_BASE_URL` | 向量模型 API 地址（vector 模式用） | 同 `LLM_BASE_URL` |
| `EMBEDDING_MODEL` | 向量模型名（vector 模式用） | `text-embedding-v3` |
| `TOP_K` | 检索返回片段数 | `3` |

## 项目结构

```
erp-sandbox-rag-assistant/
├── README.md
├── requirements.txt
├── .env.example
├── config.py              # 配置读取
├── data/
│   └── knowledge_base.md  # 竞赛规则知识库（Markdown，按 ## 分块）
├── src/
│   ├── ingest.py          # 文档加载 + 切分 + 索引构建
│   ├── retriever.py       # BM25 / 向量 检索器
│   ├── llm.py             # 大模型调用
│   ├── rag_pipeline.py    # 检索增强生成主流程
│   └── server.py          # FastAPI 服务
├── app.py                 # Streamlit 界面
├── cli.py                 # 命令行问答
└── scripts/
    └── build_index.py     # 构建索引入口
```

## 说明

- 知识库 `data/knowledge_base.md` 中的规则为通用 ERP 沙盘规则示例，**使用前请替换为你实际参赛的规则版本**（新道 / 其他平台略有差异）。
- `bm25` 模式无需联网即可检索；`vector` 模式需要可用的 Embedding API，准确率更高。
- 本项目的检索与生成是**解耦**的：可只做检索（本地问答素材库），也可接任意 OpenAI 兼容大模型。

## License

MIT
