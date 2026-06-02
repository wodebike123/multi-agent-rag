# 🤖 多智能体 RAG 系统

> 基于 LangGraph 的生产级多智能体检索增强生成系统。**Planner → Coordinator → Expert → Summary** 四阶段 Agent 工作流，**混合分块 + 三路并行检索 + BGE 重排**，FastAPI SSE 流式 + Next.js 可视化前端，附带 **LLM-as-Judge 评测体系**。

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                     用户提问                                 │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  多智能体工作流 (LangGraph 驱动)                              │
│  ┌──────────┐   ┌──────────────┐   ┌──────────┐   ┌──────┐ │
│  │ 规划器   │──▶│   协调器     │──▶│  专家们   │──▶│总结器│ │
│  │ Planner  │   │ Coordinator  │   │ Expert(s) │   │Summary│ │
│  │ (分解任务)│   │ (路由/调度)   │   │(检索+分析)│   │(合成)│ │
│  └──────────┘   └──────────────┘   └──────────┘   └──────┘ │
│                          │  Send API 并行分发                 │
│                          ▼                                   │
│              ┌──────────┬──────────┬──────────┐              │
│              │代码专家   │ 数学专家  │ 通用专家  │              │
│              │CodeExpert │MathExpert│GenExpert │              │
│              └──────────┴──────────┴──────────┘              │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  三路并行检索 (每个 Expert 内部执行)                          │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┐              │
│  │ Qdrant   │  │Elasticsearch │  │  Neo4j   │              │
│  │ 向量检索  │  │ BM25 关键词   │  │ 图谱检索  │              │
│  └────┬─────┘  └──────┬───────┘  └────┬─────┘              │
│       └────────────────┼──────────────┘                     │
│                        ▼                                     │
│               RRF 倒数排序融合                                │
│                        │                                     │
│                        ▼                                     │
│              [BGE 重排序器]                                   │
└─────────────────────────────────────────────────────────────┘
```

## ✨ 核心特性

### 🤖 多智能体工作流

| 角色 | 职责 |
|------|------|
| **规划器 (Planner)** | 分析查询意图，分解为子任务，识别需要的领域专家 |
| **协调器 (Coordinator)** | 路由任务到对应专家，管理依赖关系，处理超时和重试 |
| **专家 (Expert)** | 三路并行检索 + LLM 领域分析，输出带引用的分析报告 |
| **总结器 (Summary)** | 跨专家综合，解决观点冲突，输出含置信度的最终答案 |

### 📄 混合分块策略

- **规则分块**：代码块、LaTeX 公式、表格作为完整单元保留，不会被截断
- **语义分块**：根据 embedding 相似度检测主题边界，在自然断点处切分
- **可配置**：支持分别设置文本、代码、公式分块大小

### 🔍 三路并行检索

| 检索通道 | 技术 | 说明 |
|----------|------|------|
| 向量检索 | Qdrant + BGE Embedding | 稠密语义检索，cosine 相似度 |
| 关键词检索 | Elasticsearch BM25 | 精确词匹配 + 模糊匹配 |
| 图谱检索 | Neo4j 知识图谱 | 实体遍历 + 关系扩展 |
| **融合** | RRF (Reciprocal Rank Fusion) | 异构分数统一排序 |
| **重排** | BGE-Reranker (Cross-Encoder) | 可选，提升精确度 |

默认参数：`top_k=100`、`score_threshold=0.7`

### ⚡ 实时流式交互

- **SSE (Server-Sent Events)**：前端实时接收工作流进度
- 事件类型：`planning` → `expert_start` → `expert_complete` → `summarizing` → `done`
- Agent 状态栏 + 流式光标动画

### 📊 监控与健康检查

- **Prometheus 指标**：延迟直方图、错误计数器、Token 用量
- **健康端点**：`/health`、`/health/metrics`、`/health/ready`
- **前端指标面板**：实时自动刷新（5s 间隔）

### 🧪 评测体系

- **检索评估**：Recall@K、Precision@K、MRR、NDCG、Hit Rate（按策略对比）
- **LLM-as-Judge**：0-1 分制，评分维度包括相关性、准确性、完整性、连贯性、引用质量
- **策略对比**：单智能体 vs 多智能体基础 vs 多智能体增强 vs 深度研究
- **统一报告**：JSON 输出 + 优化建议

### 📚 多知识库管理

- 知识库 CRUD：创建/查看/修改/删除
- 文档归属：文档上传到指定知识库
- **跨库对比检索**：多知识库并行检索 + 跨库 RRF 融合 + 来源标注

## 🚀 快速开始

### 环境要求

- Docker & Docker Compose
- Python 3.11+（本地开发）
- Node.js 20+（本地开发）
- OpenAI API Key（或兼容的 API）

### 1. 配置

```bash
cd D:\RAG
cp backend/.env.example backend/.env
# 编辑 backend/.env，填入你的 OPENAI_API_KEY
```

### 2. 一键启动

```bash
docker-compose up -d
```

启动后：

| 服务 | 端口 | 用途 |
|------|------|------|
| Qdrant | 6333 | 向量数据库 |
| Neo4j | 7474/7687 | 图数据库 |
| Elasticsearch | 9200 | 关键词检索引擎 |
| Redis | 6379 | 缓存 |
| **后端 (FastAPI)** | **8000** | API + SSE |
| **前端 (Next.js)** | **3000** | 用户界面 |

### 3. 使用

1. 打开 **http://localhost:3000**
2. 切换到「📄 文档」标签，上传文件（支持 PDF、DOCX、Markdown、HTML、PPTX、XLSX、CSV）
3. 切换到「💬 对话」标签，开始提问
4. 切换到「📊 指标」标签，查看系统运行状态

## 📡 API 端点

### 文档管理

| 方法 | 端点 | 说明 |
|------|------|------|
| `POST` | `/api/v1/documents/upload` | 上传并处理文档 |
| `GET` | `/api/v1/documents/` | 列出所有文档 |
| `DELETE` | `/api/v1/documents/{id}` | 删除文档（同步清理 Qdrant/ES/Neo4j） |

### 对话

| 方法 | 端点 | 说明 |
|------|------|------|
| `POST` | `/api/v1/chat/stream` | SSE 流式对话（手动调度版） |
| `POST` | `/api/v1/chat/stream/langgraph` | SSE 流式对话（**LangGraph 版**，推荐） |
| `POST` | `/api/v1/chat/` | 非流式对话 |
| `POST` | `/api/v1/chat/langgraph` | 非流式对话（LangGraph 版） |
| `GET` | `/api/v1/chat/conversations` | 列出所有会话 |

### 知识库管理

| 方法 | 端点 | 说明 |
|------|------|------|
| `POST` | `/api/v1/knowledge-bases` | 创建知识库 |
| `GET` | `/api/v1/knowledge-bases` | 列出所有知识库 |
| `GET` | `/api/v1/knowledge-bases/{id}` | 获取知识库详情 |
| `PUT` | `/api/v1/knowledge-bases/{id}` | 更新知识库 |
| `DELETE` | `/api/v1/knowledge-bases/{id}` | 删除知识库及所有文档 |
| `POST` | `/api/v1/knowledge-bases/{id}/documents` | 向知识库上传文档 |
| `GET` | `/api/v1/knowledge-bases/{id}/documents` | 列出知识库中的文档 |
| `POST` | `/api/v1/knowledge-bases/compare` | **跨知识库对比检索** |
| `GET` | `/api/v1/knowledge-bases/{id}/export` | 导出知识库元数据 |

### 健康与监控

| 方法 | 端点 | 说明 |
|------|------|------|
| `GET` | `/health` | 服务整体健康状态 |
| `GET` | `/health/metrics` | 详细指标快照 |
| `GET` | `/health/ready` | K8s 就绪探针 |
| `GET` | `/metrics` | Prometheus 刮取端点 |

## 🧪 评测

```bash
cd evaluation
pip install -r requirements.txt

# 完整评测
python run_eval.py

# 快速模式（更少测试用例）
python run_eval.py --quick

# 仅检索评估
python run_eval.py --skip-generation

# 仅生成质量评估
python run_eval.py --skip-retrieval
```

输出文件保存在 `evaluation/results/`：
- `retrieval_eval.json` — 各策略检索指标
- `judge_eval.json` — LLM-as-Judge 各策略评分
- `unified_report_*.json` — 合并报告 + 优化建议

## 📁 项目结构

```
D:\RAG\
├── backend/                        # 后端 (Python/FastAPI)
│   ├── app/
│   │   ├── main.py                 # FastAPI 入口
│   │   ├── config.py               # 全局配置
│   │   ├── api/                    # 接口层
│   │   │   ├── upload.py           # 文档上传接口
│   │   │   ├── chat.py             # SSE 流式对话 + LangGraph 端点
│   │   │   ├── health.py           # 健康/指标接口
│   │   │   └── knowledge_base.py   # 多知识库管理接口
│   │   ├── agents/                 # 智能体层
│   │   │   ├── planner.py          # 任务规划器
│   │   │   ├── coordinator.py      # 手动调度协调器
│   │   │   ├── expert.py           # 领域专家
│   │   │   ├── summary.py          # 答案总结器
│   │   │   ├── workflow.py         # 旧版工作流入口
│   │   │   └── langgraph_workflow.py  # LangGraph 工作流（推荐）
│   │   ├── chunking/               # 文档分块
│   │   │   ├── rule_based.py       # 规则分块(代码/公式/表格保护)
│   │   │   ├── semantic.py         # 语义分块(主题边界检测)
│   │   │   └── hybrid.py           # 混合分块策略
│   │   ├── retrieval/              # 检索层
│   │   │   ├── vector_store.py     # Qdrant 向量库
│   │   │   ├── graph_store.py      # Neo4j 图库
│   │   │   ├── keyword_search.py   # Elasticsearch 关键词
│   │   │   ├── reranker.py         # BGE 重排序器
│   │   │   └── orchestrator.py     # 三路并行编排 + RRF 融合
│   │   ├── parsing/                # 文档解析
│   │   │   ├── parser.py           # 多格式解析器
│   │   │   └── extractor.py        # 知识抽取器
│   │   ├── services/               # 基础服务
│   │   │   ├── llm.py              # LLM 调用 (OpenAI SDK + 重试)
│   │   │   └── embedding.py        # 文本向量化 (BGE)
│   │   ├── monitoring/             # 监控采集
│   │   │   └── metrics.py          # Prometheus 指标
│   │   └── models/
│   │       └── schemas.py          # Pydantic 数据模型
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                       # 前端 (Next.js/TypeScript)
│   ├── app/
│   │   ├── page.tsx                 # 主页面（标签切换）
│   │   ├── layout.tsx              # 根布局
│   │   ├── globals.css             # 全局样式 + Tailwind
│   │   ├── components/
│   │   │   ├── Chat.tsx            # SSE 流式聊天组件
│   │   │   ├── FileUpload.tsx      # 文件上传组件
│   │   │   ├── AgentFlow.tsx       # 工作流可视化
│   │   │   └── MetricsPanel.tsx    # 实时指标面板
│   │   └── lib/
│   │       └── api.ts              # API 客户端 + SSE 流处理
│   ├── package.json
│   └── Dockerfile
├── evaluation/                     # 评测体系
│   ├── run_eval.py                 # 统一评测入口
│   ├── eval_retrieval.py           # 检索指标评估
│   ├── eval_judge.py               # LLM-as-Judge 评估
│   └── requirements.txt
├── docker-compose.yml              # 全栈编排
└── README.md
```

## ⚙️ 配置项

主要环境变量（详见 `backend/.env.example`）：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OPENAI_API_KEY` | — | OpenAI API 密钥（必填） |
| `LLM_MODEL` | `gpt-4` | Agent 使用的 LLM 模型 |
| `EMBEDDING_MODEL` | `BAAI/bge-large-zh-v1.5` | 文本向量化模型 |
| `RETRIEVAL_TOP_K` | `100` | 检索最大返回数 |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.7` | 检索最低相似度阈值 |
| `ENABLE_RERANKER` | `true` | 是否启用 BGE 重排 |
| `CHUNK_SIZE` | `512` | 文本分块大小 |
| `CHUNK_OVERLAP` | `64` | 分块重叠大小 |

## 🛠️ 技术栈

| 层级 | 技术 |
|------|------|
| **Agent 编排** | LangGraph (StateGraph + Send API) |
| **后端框架** | FastAPI + SSE (sse-starlette) |
| **前端框架** | Next.js 14 + TypeScript + Tailwind CSS |
| **向量库** | Qdrant |
| **图数据库** | Neo4j (Cypher + 全文索引) |
| **检索引擎** | Elasticsearch (BM25) |
| **嵌入模型** | BAAI/bge-large-zh-v1.5 |
| **重排模型** | BAAI/bge-reranker-large (Cross-Encoder) |
| **LLM** | OpenAI GPT-4 (可替换 Anthropic/DeepSeek) |
| **监控** | Prometheus + 自定义指标采集 |
| **评测** | 自研 LLM-as-Judge (0-1 分制, 五维评分) |

## 📄 许可证

MIT
