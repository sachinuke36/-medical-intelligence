---
title: Medical Intelligence
emoji: 💊
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.37.0
app_file: app.py
pinned: false
license: mit
---

# Medical Intelligence

> AI-powered Multi-Agent RAG System for Healthcare Professionals

Medical Intelligence is a comprehensive medical information assistant designed for healthcare professionals. It leverages a multi-agent architecture with LangGraph, hybrid retrieval (dense + sparse), and multiple specialized agents to provide accurate, referenced medical information.

## Features

- **Multi-Agent System**: Specialized agents for different query types
  - Medical Literature Agent: Drug information, indications, mechanisms
  - Drug Safety Agent: Interactions, adverse effects, contraindications
  - Clinical Decision Agent: Dosing, treatment recommendations
  - Chat Agent: General conversation with context awareness

- **Hybrid Retrieval**: Dense (semantic) + sparse (BM25) retrieval with Milvus

- **Safety Guardrails**:
  - Input validation and PII detection
  - Output filtering and medical disclaimers
  - Emergency situation detection

- **Conversation Memory**: Session-based context across queries

- **RAGAS Evaluation**: Built-in evaluation framework for quality assessment

- **Full Stack Deployment**: React frontend, FastAPI backend, Docker orchestration

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        React Frontend                            │
│              (Chat UI, Session Management, Streaming)            │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      FastAPI Backend                             │
│           (REST API, WebSocket, Rate Limiting)                   │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Input Guardrails                               │
│        (PII Detection, Injection Prevention)                     │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    LangGraph Supervisor                          │
│              (Query Router, Agent Orchestration)                 │
├─────────────┬─────────────┬─────────────┬───────────────────────┤
│  Medical    │  Drug       │  Clinical   │        Chat           │
│  Literature │  Safety     │  Decision   │        Agent          │
│  Agent      │  Agent      │  Agent      │                       │
└─────────────┴─────────────┴─────────────┴───────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Hybrid Retrieval                               │
│            (Dense + Sparse + Reranking)                          │
├─────────────────────────────────────────────────────────────────┤
│                     Milvus Vector DB                             │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Output Guardrails                              │
│        (Content Filter, Medical Disclaimers)                     │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 20+
- Docker and Docker Compose
- Groq API Key (free tier available)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/medical-intelligence.git
cd medical-intelligence
```

2. **Set up environment**
```bash
cp .env.example .env
# Edit .env with your GROQ_API_KEY
```

3. **Install dependencies**
```bash
# Backend
poetry install

# Frontend
cd frontend && npm install && cd ..
```

4. **Start development services**
```bash
# Start Redis and Milvus
make dev-services-up

# Start backend
make run-api

# Start frontend (in another terminal)
make frontend-dev
```

5. **Access the application**
- Frontend: http://localhost:3000
- API Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

### Docker Deployment

```bash
# Build and start all services
make docker-prod-build
make docker-prod-up

# View logs
make docker-prod-logs
```

## Project Structure

```
medical-intelligence/
├── src/
│   ├── agents/           # Specialized medical agents
│   ├── api/              # FastAPI application
│   ├── evaluation/       # RAGAS evaluation framework
│   ├── graph/            # LangGraph supervisor and nodes
│   ├── guardrails/       # Input/output safety
│   ├── ingestion/        # Document ingestion pipeline
│   ├── llm/              # LLM integration (Groq)
│   ├── memory/           # Conversation memory
│   ├── models/           # Data models
│   ├── observability/    # Logging, metrics, tracing
│   ├── retrieval/        # Hybrid retrieval system
│   └── utils/            # Performance utilities
├── frontend/             # React TypeScript frontend
├── tests/
│   ├── unit/             # Unit tests
│   ├── integration/      # Integration tests
│   ├── e2e/              # End-to-end tests
│   └── load/             # Load testing (Locust)
├── infrastructure/       # Prometheus, Grafana configs
├── config/               # Configuration management
├── docker-compose.yml    # Production deployment
└── Makefile              # Development commands
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check with components |
| `/health/live` | GET | Kubernetes liveness probe |
| `/health/ready` | GET | Kubernetes readiness probe |
| `/query` | POST | Process medical query |
| `/query/feedback` | POST | Submit feedback |
| `/sessions` | POST | Create new session |
| `/sessions/{id}` | GET/DELETE | Get/delete session |
| `/ws/{client_id}` | WebSocket | Streaming queries |

## Example Queries

**Medical Literature:**
- "What is metformin used for?"
- "How does lisinopril work?"
- "What drug class is amlodipine?"

**Drug Safety:**
- "What are the interactions between warfarin and aspirin?"
- "What are the side effects of metformin?"
- "Is ibuprofen safe during pregnancy?"

**Clinical Decision:**
- "What is the recommended dose of metformin for type 2 diabetes?"
- "What monitoring is needed for warfarin therapy?"

## Configuration

Key environment variables:

```bash
# Required
GROQ_API_KEY=gsk_...

# LLM
LLM_MODEL_MAIN=llama-3.3-70b-versatile
LLM_TEMPERATURE=0.1

# Vector DB
MILVUS_HOST=localhost
MILVUS_PORT=19530

# Retrieval
RETRIEVAL_TOP_K=10
HYBRID_ALPHA=0.5

# Cache
REDIS_URL=redis://localhost:6379/0
```

## Testing

```bash
# Run all tests
make test

# Run unit tests only
make test-unit

# Run integration tests
make test-integration

# Run with coverage
make test-cov

# Load testing
locust -f tests/load/locustfile.py --host=http://localhost:8000
```

## Observability

- **Prometheus Metrics**: http://localhost:9090
- **Grafana Dashboards**: http://localhost:3001 (admin/admin)
- **Structured Logging**: JSON format with correlation IDs

## Development

```bash
# Format code
make format

# Run linters
make lint

# Check types
poetry run mypy src/

# Generate docs
make docs
```

## Data Ingestion

```bash
# Ingest sample drug data
make ingest-sample

# Ingest specific drugs
make ingest-openfda DRUGS="metformin lisinopril warfarin"
```

## Security Considerations

- **HIPAA Awareness**: Medical disclaimers on all responses
- **PII Detection**: Automatic redaction of personal information
- **No Diagnosis**: System explicitly avoids diagnostic claims
- **Emergency Detection**: Redirects emergency queries appropriately
- **Rate Limiting**: Protects against abuse
- **API Key Auth**: Optional authentication for production

## Important Medical Disclaimer

This tool provides **educational information only** and should not be considered medical advice. It is designed for healthcare professionals to access drug information and clinical decision support.

**Always**:
- Verify critical information with authoritative sources
- Consult appropriate medical references for clinical decisions
- Never rely solely on AI-generated medical information

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Write tests for new functionality
4. Run the test suite
5. Submit a pull request

## Acknowledgments

- FDA OpenFDA for drug label data
- Groq for LLM API access
- LangGraph for agent orchestration
- Milvus for vector storage
