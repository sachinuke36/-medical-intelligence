.PHONY: install install-dev test lint format clean run-api run-ingest docker-up docker-down

# Python
PYTHON := python3
POETRY := poetry

# Installation
install:
	$(POETRY) install

install-dev:
	$(POETRY) install --with dev

# Testing
test:
	$(POETRY) run pytest tests/ -v

test-cov:
	$(POETRY) run pytest tests/ -v --cov=src --cov-report=html

test-unit:
	$(POETRY) run pytest tests/unit/ -v

test-integration:
	$(POETRY) run pytest tests/integration/ -v

# Linting and formatting
lint:
	$(POETRY) run ruff check src/ api/ tests/
	$(POETRY) run mypy src/ api/

format:
	$(POETRY) run black src/ api/ tests/
	$(POETRY) run ruff check --fix src/ api/ tests/

# Running
run-api:
	$(POETRY) run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

run-api-prod:
	$(POETRY) run uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4

# Ingestion scripts
ingest-openfda:
	$(POETRY) run python scripts/ingest_openfda.py --drugs $(DRUGS)

ingest-sample:
	$(POETRY) run python scripts/ingest_openfda.py --drugs aspirin ibuprofen acetaminophen metformin lisinopril

# Full pipeline: ingest, embed, and store
ingest-and-embed:
	$(POETRY) run python scripts/ingest_and_embed.py --drugs $(DRUGS)

ingest-and-embed-sample:
	$(POETRY) run python scripts/ingest_and_embed.py --drugs aspirin ibuprofen warfarin metformin

# Evaluation
run-evaluation:
	$(POETRY) run python scripts/run_evaluation.py

# Docker
docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

docker-build:
	docker-compose -f docker/docker-compose.yml build

docker-logs:
	docker-compose -f docker/docker-compose.yml logs -f

# Database - Development mode (Milvus standalone)
dev-services-up:
	docker-compose -f docker/docker-compose.dev.yml up -d

dev-services-down:
	docker-compose -f docker/docker-compose.dev.yml down

# Legacy Milvus commands (without docker-compose)
milvus-up:
	docker run -d --name milvus-standalone \
		-p 19530:19530 \
		-p 9091:9091 \
		-v milvus_data:/var/lib/milvus \
		milvusdb/milvus:latest

milvus-down:
	docker stop milvus-standalone && docker rm milvus-standalone

milvus-health:
	curl -s http://localhost:9091/healthz || echo "Milvus not running"

# Cleanup
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	rm -rf htmlcov/
	rm -rf .coverage

clean-data:
	rm -rf data/processed/*
	rm -rf data/raw/*
	touch data/processed/.gitkeep
	touch data/raw/.gitkeep

# Frontend
frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

# Production Docker
docker-prod-build:
	docker compose build --no-cache

docker-prod-up:
	docker compose up -d

docker-prod-down:
	docker compose down

docker-prod-restart:
	docker compose restart

docker-prod-logs:
	docker compose logs -f --tail=100

docker-clean:
	docker compose down -v --remove-orphans
	docker system prune -f

# Health Checks
health:
	@curl -s http://localhost:8000/health | python -m json.tool 2>/dev/null || echo "API not available"

health-ready:
	@curl -s http://localhost:8000/health/ready | python -m json.tool 2>/dev/null || echo "API not available"

# Help
help:
	@echo "Medical Intelligence - Available Commands"
	@echo "=========================================="
	@echo ""
	@echo "Development:"
	@echo "  install        - Install production dependencies"
	@echo "  install-dev    - Install development dependencies"
	@echo "  test           - Run all tests"
	@echo "  test-cov       - Run tests with coverage"
	@echo "  lint           - Run linters"
	@echo "  format         - Format code"
	@echo "  run-api        - Run FastAPI development server"
	@echo ""
	@echo "Data:"
	@echo "  ingest-sample  - Ingest sample drug data from OpenFDA"
	@echo ""
	@echo "Docker (Development):"
	@echo "  dev-services-up   - Start dev dependencies"
	@echo "  dev-services-down - Stop dev dependencies"
	@echo ""
	@echo "Docker (Production):"
	@echo "  docker-prod-build - Build all images"
	@echo "  docker-prod-up    - Start all services"
	@echo "  docker-prod-down  - Stop all services"
	@echo "  docker-prod-logs  - View logs"
	@echo ""
	@echo "Frontend:"
	@echo "  frontend-install - Install frontend deps"
	@echo "  frontend-dev     - Start frontend dev server"
	@echo "  frontend-build   - Build for production"
	@echo ""
	@echo "Utilities:"
	@echo "  health         - Check API health"
	@echo "  clean          - Clean build artifacts"
