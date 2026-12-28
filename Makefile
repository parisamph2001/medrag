.PHONY: install data eval build ask serve test lint

install:
	pip install -e ".[api,dev]"

data:
	./scripts/download_data.sh

eval:
	medrag eval-liveqa
	medrag eval-medquad -n 2000

build:
	medrag build

ask:
	medrag ask "What are the treatments for Noonan syndrome?"

serve:
	uvicorn medrag.api:app --reload

test:
	pytest -q

lint:
	ruff check src tests
