.PHONY: install ingest dev start test clean help

PYTHON  := python3
BACKEND := backend
DOCS    := documents

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*##"}{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

install:  ## Install Python dependencies
	cd $(BACKEND) && $(PYTHON) -m pip install -r requirements.txt

ingest:  ## Ingest all documents from ./documents/
	cd $(BACKEND) && $(PYTHON) ingest.py --path ../$(DOCS)/

ingest-stats:  ## Show vector store statistics
	cd $(BACKEND) && $(PYTHON) ingest.py --stats

reset:  ## Clear the vector store (with confirmation)
	cd $(BACKEND) && $(PYTHON) ingest.py --reset

dev:  ## Start the dev server (single worker, auto-reload)
	cd $(BACKEND) && $(PYTHON) -m uvicorn main:app --reload --host 0.0.0.0 --port 8000

start:  ## Start the production server (multi-worker)
	cd $(BACKEND) && $(PYTHON) main.py

docker-build:  ## Build Docker image
	docker build -t support-ai:latest .

docker-up:  ## Start with Docker Compose
	docker compose up

clean:  ## Remove ChromaDB data (irreversible)
	rm -rf data/chroma/*
