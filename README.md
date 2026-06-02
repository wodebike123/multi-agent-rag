# Multi-Agent RAG System

A production-grade multi-agent Retrieval-Augmented Generation (RAG) system with **Planner/Coordinator/Expert/Summary** agent workflow, **hybrid chunking**, **triple-path retrieval** (Qdrant + Neo4j + Elasticsearch), and **real-time SSE streaming**.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     User Query                               │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Multi-Agent Workflow                                        │
│  ┌──────────┐   ┌──────────────┐   ┌──────────┐   ┌──────┐ │
│  │ Planner  │──▶│ Coordinator  │──▶│ Expert(s)│──▶│Summary│ │
│  │ (Decomp) │   │ (Route/Sched)│   │(Retrieve │   │(Synth)│ │
│  │          │   │              │   │ &Analyze)│   │      │ │
│  └──────────┘   └──────────────┘   └──────────┘   └──────┘ │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Triple-Path Retrieval (Parallel)                            │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┐              │
│  │ Qdrant   │  │ Elasticsearch│  │  Neo4j   │              │
│  │ (Vector) │  │ (BM25/Keyword│  │ (Graph)  │              │
│  └────┬─────┘  └──────┬───────┘  └────┬─────┘              │
│       └────────────────┼──────────────┘                     │
│                        ▼                                     │
│              Reciprocal Rank Fusion                          │
│                        │                                     │
│                        ▼                                     │
│              [BGE Reranker]                                  │
└─────────────────────────────────────────────────────────────┘
```

## Key Features

### 🤖 Multi-Agent Workflow
- **Planner**: Decomposes queries into sub-tasks, identifies required domains
- **Coordinator**: Routes tasks, manages dependencies, handles timeouts
- **Expert Agents**: Domain-specific retrieval + LLM analysis with citations
- **Summary Agent**: Synthesizes findings, resolves contradictions, assigns confidence

### 📄 Hybrid Chunking
- **Rule-based**: Preserves code blocks, formulas (LaTeX), and tables as intact units
- **Semantic**: Splits text at natural topic boundaries using embedding similarity
- **Configurable**: chunk_size, overlap, and code/table/formula-specific sizing

### 🔍 Triple-Path Retrieval
- **Vector Search** (Qdrant): Dense embeddings with cosine similarity, top_k=100
- **Keyword Search** (Elasticsearch): BM25 with fuzzy matching, score_threshold=0.7
- **Graph Search** (Neo4j): Entity traversal with full-text and relation expansion
- **RRF Fusion**: Reciprocal Rank Fusion combines heterogeneous scores
- **BGE Reranker**: Cross-encoder precision refinement (optional)

### ⚡ Real-time Streaming
- **SSE (Server-Sent Events)**: Frontend receives real-time workflow progress
- Event types: `planning`, `expert_start`, `expert_complete`, `summarizing`, `done`
- Agent status bar with streaming cursor animation

### 📊 Monitoring & Health
- **Prometheus Metrics**: Latency histograms, error counters, token usage
- **Health Endpoints**: `/health`, `/health/metrics`, `/health/ready`
- **Metrics Panel**: Real-time dashboard in frontend with auto-refresh

### 🧪 Evaluation Suite
- **Retrieval Eval**: Recall@K, Precision@K, MRR, NDCG, Hit Rate per strategy
- **LLM-as-Judge**: 0-1 scoring on Relevance, Accuracy, Completeness, Coherence, Citations
- **Strategy Comparison**: Single-agent vs Multi-agent vs Deep Research
- **Unified Reports**: JSON output with recommendations

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.11+ (for local dev)
- Node.js 20+ (for local dev)
- OpenAI API key

### 1. Clone & Configure
```bash
cd D:\RAG
cp backend/.env.example backend/.env
# Edit backend/.env with your OPENAI_API_KEY
```

### 2. Launch with Docker
```bash
docker-compose up -d
```

This starts:
- **Qdrant** (vector DB) on port 6333
- **Neo4j** (graph DB) on ports 7474/7687
- **Elasticsearch** on port 9200
- **Redis** on port 6379
- **Backend** (FastAPI) on port 8000
- **Frontend** (Next.js) on port 3000

### 3. Access
- **Frontend**: http://localhost:3000
- **API Docs**: http://localhost:8000/docs
- **Health**: http://localhost:8000/health
- **Metrics**: http://localhost:8000/health/metrics

### 4. Upload Documents
Use the **Documents** tab to upload files (PDF, DOCX, Markdown, HTML, PPTX, XLSX, CSV).

### 5. Ask Questions
Switch to the **Chat** tab and start querying your documents.

## API Endpoints

### Documents
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/documents/upload` | Upload & process document |
| `GET` | `/api/v1/documents/` | List documents |
| `DELETE` | `/api/v1/documents/{id}` | Delete document |

### Chat
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/chat/stream` | SSE streaming chat |
| `POST` | `/api/v1/chat/` | Non-streaming chat |
| `GET` | `/api/v1/chat/conversations` | List conversations |

### Health & Metrics
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health status |
| `GET` | `/health/metrics` | Detailed metrics snapshot |
| `GET` | `/health/ready` | Kubernetes readiness probe |
| `GET` | `/metrics` | Prometheus scrape endpoint |

## Running Evaluation

```bash
cd evaluation
pip install -r requirements.txt

# Full evaluation
python run_eval.py

# Quick mode (fewer test cases)
python run_eval.py --quick

# Retrieval only
python run_eval.py --skip-generation

# Generation only
python run_eval.py --skip-retrieval
```

Output files are saved to `evaluation/results/`:
- `retrieval_eval.json` — Per-strategy retrieval metrics
- `judge_eval.json` — LLM-as-Judge scores per strategy
- `unified_report_*.json` — Combined report with recommendations

## Project Structure

```
D:\RAG\
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── config.py            # Centralized settings
│   │   ├── api/                 # API endpoints
│   │   │   ├── upload.py        # Document upload
│   │   │   ├── chat.py          # SSE streaming chat
│   │   │   └── health.py        # Health/metrics
│   │   ├── agents/              # Multi-agent workflow
│   │   │   ├── planner.py       # Task decomposition
│   │   │   ├── coordinator.py   # Orchestration & routing
│   │   │   ├── expert.py        # Domain analysis
│   │   │   ├── summary.py       # Answer synthesis
│   │   │   └── workflow.py      # Workflow entry point
│   │   ├── chunking/            # Document chunking
│   │   │   ├── rule_based.py    # Code/table/formula preservation
│   │   │   ├── semantic.py      # Semantic boundary detection
│   │   │   └── hybrid.py        # Combined strategy
│   │   ├── retrieval/           # Retrieval infrastructure
│   │   │   ├── vector_store.py  # Qdrant integration
│   │   │   ├── graph_store.py   # Neo4j integration
│   │   │   ├── keyword_search.py# Elasticsearch BM25
│   │   │   ├── reranker.py      # BGE cross-encoder
│   │   │   └── orchestrator.py  # Parallel retrieval + RRF
│   │   ├── parsing/             # Document parsing
│   │   │   ├── parser.py        # Multi-format parser
│   │   │   └── extractor.py     # Knowledge extraction
│   │   ├── services/            # Core services
│   │   │   ├── llm.py           # LLM API with retry
│   │   │   └── embedding.py     # Text vectorization
│   │   ├── monitoring/          # Metrics collection
│   │   │   └── metrics.py       # Prometheus metrics
│   │   └── models/
│   │       └── schemas.py       # Pydantic data models
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app/
│   │   ├── page.tsx             # Main page with tabs
│   │   ├── layout.tsx           # Root layout
│   │   ├── globals.css          # Global styles + Tailwind
│   │   ├── components/
│   │   │   ├── Chat.tsx         # SSE streaming chat
│   │   │   ├── FileUpload.tsx   # Document upload UI
│   │   │   ├── AgentFlow.tsx    # Workflow visualization
│   │   │   └── MetricsPanel.tsx # Real-time metrics
│   │   └── lib/
│   │       └── api.ts           # API client + SSE helper
│   ├── package.json
│   ├── tsconfig.json
│   └── Dockerfile
├── evaluation/
│   ├── run_eval.py              # Unified evaluation runner
│   ├── eval_retrieval.py        # Retrieval metrics evaluation
│   ├── eval_judge.py            # LLM-as-a-Judge evaluation
│   ├── requirements.txt
│   └── results/                 # Evaluation output
├── docker-compose.yml           # Full stack orchestration
└── README.md
```

## Configuration

Key environment variables (see `backend/.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI API key (required) |
| `LLM_MODEL` | `gpt-4` | LLM model for agents |
| `EMBEDDING_MODEL` | `BAAI/bge-large-zh-v1.5` | Embedding model |
| `RETRIEVAL_TOP_K` | `100` | Max retrieval results |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.7` | Minimum score threshold |
| `RERANKER_MODEL` | `BAAI/bge-reranker-large` | Cross-encoder model |
| `ENABLE_RERANKER` | `true` | Enable/disable reranker |
| `CHUNK_SIZE` | `512` | Text chunk size |
| `CHUNK_OVERLAP` | `64` | Chunk overlap |
| `MAX_UPLOAD_SIZE_MB` | `50` | Max upload size |

## License

MIT
