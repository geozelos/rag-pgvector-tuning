# Operator shortcuts for rag-pgvector-tuning.
#
# Compose CLI: use V2 when available. If `docker compose` fails on your machine, run:
#   make up COMPOSE=docker-compose
#
COMPOSE ?= docker compose
export DATABASE_URL ?= postgresql://rag:rag@localhost:5433/rag

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show available targets
	@echo "rag-pgvector-tuning — common tasks"
	@echo ""
	@echo "  Tip: if \`docker compose\` fails, use COMPOSE=docker-compose (e.g. make up COMPOSE=docker-compose)"
	@echo ""
	@grep -E '^[a-zA-Z0-9_.-]+:.*?## ' $(MAKEFILE_LIST) | sort | sed 's/Makefile://' | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

.PHONY: up
up: ## Start Postgres + API (build images)
	$(COMPOSE) up --build -d

.PHONY: down
down: ## Stop and remove containers
	$(COMPOSE) down

.PHONY: ps
ps: ## Show compose service status
	$(COMPOSE) ps

.PHONY: logs
logs: ## Follow API container logs
	$(COMPOSE) logs -f api

.PHONY: postgres-only
postgres-only: ## Start only Postgres (Option B: API on host)
	$(COMPOSE) up -d postgres

.PHONY: migrate
migrate: ## Apply SQL migrations (uses DATABASE_URL)
	uv run python scripts/migrate.py

.PHONY: test
test: ## Run full pytest with coverage (integration skips if DB down)
	uv run pytest tests/ -q --cov=rag --cov-branch

.PHONY: test-unit
test-unit: ## Run pytest without integration tests
	uv run pytest tests/ -q --cov=rag --cov-branch -m "not integration"

.PHONY: integration
integration: ## Run PostgreSQL integration tests (needs Postgres on DATABASE_URL)
	uv run pytest tests/test_integration_api.py tests/test_integration_plan_cache.py -m integration -v --no-cov

.PHONY: security
security: ## Bandit + pip-audit (matches CI security job shape)
	uv run bandit -r src/rag scripts -ll -c pyproject.toml
	uv export --frozen --no-dev --no-emit-project --no-hashes -o .deps-audit.txt
	uv run pip-audit -r .deps-audit.txt
	@rm -f .deps-audit.txt

.PHONY: openapi-snapshot
openapi-snapshot: ## Regenerate tests/fixtures/openapi.json after API schema changes
	UPDATE_OPENAPI_SNAPSHOT=1 uv run pytest tests/test_openapi_contract.py -q

.PHONY: seed-demo
seed-demo: ## Seed dense demo corpus (needs running API; default 10000 chunks)
	uv run python scripts/seed_demo_corpus.py --chunks 10000 --tenant-id demo

.PHONY: benchmark-latency
benchmark-latency: ## Run ef_search latency benchmark and write docs/benchmarks/*
	uv run python scripts/benchmark_ef_search.py --tenant-id demo --corpus-chunks 10000

.PHONY: demo
demo: ## Lab wow: seed + modest HNSW rebuild + latency×recall chart (API must be up)
	uv run python scripts/demo_latency_recall.py --wait-only
	uv run python scripts/seed_demo_corpus.py --chunks 10000 --tenant-id demo
	uv run python scripts/rebuild_demo_hnsw.py --m 6 --ef-construction 16
	uv run --with pillow python scripts/demo_latency_recall.py --corpus-chunks 10000 --k 20 --hnsw-m 6 --ef-construction 16
	@echo ""
	@echo "Chart: docs/assets/latency-recall-chart.txt (and .png if Pillow installed)"
	@echo "This demo leaves a deliberately weak HNSW index (m=6, ef_construction=16)."
	@echo "Rebuild the default index before loading your own documents:"
	@echo "  uv run python scripts/rebuild_demo_hnsw.py --m 16 --ef-construction 64"
	@echo "Stop the stack with: make down"

.PHONY: readme-assets
readme-assets: ## Regenerate docs/assets/*.png from live retrieve responses
	uv run --with pillow python scripts/generate_readme_assets.py

.PHONY: recall-check
recall-check: ## Batch recall vs exact oracle on examples/questions.demo.jsonl (API must be up)
	uv run rag-cli recall-check \
		--questions examples/questions.demo.jsonl \
		--ef-search 40 --k 20 --tenant-id demo --json

.PHONY: compare
compare: ## Show passages a fast search misses versus the exact top-k (API must be up)
	uv run rag-cli compare \
		--query "PostgreSQL pgvector embedding metadata filter jsonb" \
		--k 20 --ef-search 20 --tenant-id demo
