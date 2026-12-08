# ==========================================================
# sentiment-analyzer - Makefile
# ----------------------------------------------------------
# Unified interface for development, testing, and Docker
# workflows. Run `make help` to see available targets.
# ==========================================================

.DEFAULT_GOAL := help

# bash with pipefail, so a failure inside a pipeline fails the recipe
# (e.g. `uv export | sed` in `make audit`).
SHELL       := bash
.SHELLFLAGS := -eu -o pipefail -c

# ----------------------------------------------------------
# Variables
# ----------------------------------------------------------

SOURCE         := sentiment_analyzer
HOST           ?= 127.0.0.1
PORT           ?= 8000
# pytest output for `make test`: verbose by default; TEST_VERBOSITY=-q for dots
TEST_VERBOSITY ?= -v
# Extra pytest arguments, e.g. `make test ARGS="-k jobs -x"`
ARGS           ?=

# Advisories accepted for `make audit`. Each needs a reason and a re-check
# trigger; see docs/todos/01_general_audit.md (SEC-10).
#   chromadb CVE-2026-45829/45830/45831/45833: Chroma *HTTP server* only
#   (/api/v2 collection endpoints, server auth/RBAC). We embed Chroma
#   in-process (PersistentClient) and never run or expose its server.
#   No fixed release as of 2026-11-25 (latest 1.5.9). Re-check on upgrade.
AUDIT_IGNORES := \
	GHSA-f4j7-r4q5-qw2c PYSEC-2026-311 \
	GHSA-36p7-vc44-83pf PYSEC-2026-3814 \
	GHSA-2wm9-hf6c-p5cr PYSEC-2026-3813 \
	GHSA-xph7-9rjv-w5fr PYSEC-2026-3815

# ----------------------------------------------------------
# Help
# ----------------------------------------------------------

.PHONY: help
help: ## Show this help message
	@echo ""
	@echo "  sentiment-analyzer"
	@echo "  ===================="
	@echo ""
	@awk 'BEGIN {FS = ":.*?## "} \
		/^##@/ {printf "\n  \033[1m%s\033[0m\n", substr($$0, 5)} \
		/^[a-zA-Z_-]+:.*?## / {printf "    \033[36m%-16s\033[0m %s\n", $$1, $$2}' \
		$(MAKEFILE_LIST)
	@echo ""

# ----------------------------------------------------------
# Environment Setup
# ----------------------------------------------------------
##@ Setup

.PHONY: venv
venv: ## Create a virtual environment (Python version from .python-version)
	uv venv --python-preference only-managed

.PHONY: install
install: ## Install runtime dependencies incl. the ml + frontend extras
	uv sync --locked --all-extras --no-dev

.PHONY: install-dev
install-dev: ## Install everything: extras + dev + test tooling
	uv sync --locked --all-extras --group dev

.PHONY: install-test
install-test: ## Install extras + test dependencies
	uv sync --locked --all-extras --group test

.PHONY: update
update: ## Upgrade all dependency versions in the lockfile
	uv lock --upgrade

.PHONY: hooks
hooks: ## Install the pre-commit git hooks
	uv run pre-commit install

# ----------------------------------------------------------
# Code Quality (target dirs configured in pyproject.toml)
# ----------------------------------------------------------
##@ Code quality

.PHONY: format
format: ## Auto-format code
	uv run ruff format

.PHONY: format-check
format-check: ## Check formatting without changes
	uv run ruff format --check

.PHONY: lint
lint: ## Run linter and type checker
	uv run ruff check
	uv run mypy

.PHONY: typecheck
typecheck: ## Run the type checker only (mypy)
	uv run mypy

.PHONY: fix
fix: ## Auto-fix lint issues
	uv run ruff check --fix

# ----------------------------------------------------------
# Testing
# ----------------------------------------------------------
##@ Testing

.PHONY: test
test: ## Run tests verbosely with coverage (fails under the threshold; ARGS=...)
	uv run pytest $(TEST_VERBOSITY) $(ARGS)

.PHONY: check
check: format-check lint test ## Run the CI checks: format-check, lint, test

.PHONY: snapshot
snapshot: ## Regenerate the OpenAPI contract snapshot after an intended API change
	UPDATE_SNAPSHOTS=1 uv run pytest tests/test_openapi.py --no-cov

.PHONY: audit
audit: ## Scan locked dependencies for known vulnerabilities (pip-audit)
	@# torch is locked as a local "+cpu" build from the PyTorch index; audit the
	@# matching upstream PyPI release instead (same source, same advisories).
	uv export --frozen --all-extras --no-dev --no-hashes --no-emit-project --quiet \
		| sed -E 's/^(torch==[^+ ]+)\+cpu/\1/' > .audit-requirements.txt
	status=0; uvx pip-audit --disable-pip --no-deps --progress-spinner off \
		$(addprefix --ignore-vuln ,$(AUDIT_IGNORES)) -r .audit-requirements.txt \
		|| status=$$?; rm -f .audit-requirements.txt; exit $$status

# ----------------------------------------------------------
# Running
# ----------------------------------------------------------
##@ Running

.PHONY: run
run: ## Start the FastAPI dev server (HOST=127.0.0.1 PORT=8000)
	uv run uvicorn $(SOURCE).main:app --reload --host $(HOST) --port $(PORT)

.PHONY: frontend
frontend: ## Start the Streamlit frontend on port 8501 (ASA_API_URL / ASA_API_KEY)
	uv run streamlit run frontend/app.py

.PHONY: rag-bootstrap
rag-bootstrap: ## Seed the RAG vector store with starter documents (stop the API first)
	uv run python -m $(SOURCE).scripts.bootstrap_rag_store

# ----------------------------------------------------------
# Docker (managed via docker-compose.yml)
# ----------------------------------------------------------
##@ Docker

.PHONY: docker-build
docker-build: ## Build the API and UI images (same targets as CI and releases)
	docker build --target api -t sentiment-analyzer-api:local .
	docker build --target frontend -t sentiment-analyzer-ui:local .

.PHONY: docker-up
docker-up: ## Build and start the API (:8000) and UI (:8501) containers
	docker compose up --build -d

.PHONY: docker-down
docker-down: ## Stop and remove containers
	docker compose down

.PHONY: docker-logs
docker-logs: ## Tail container logs
	docker compose logs -f

# ----------------------------------------------------------
# Housekeeping
# ----------------------------------------------------------
##@ Housekeeping

.PHONY: clean
clean: ## Remove caches, coverage and build output (keeps .venv and data)
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml \
		dist build *.egg-info .audit-requirements.txt
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
