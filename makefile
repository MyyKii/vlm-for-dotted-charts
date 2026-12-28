.PHONY: check lint format fix test cov

check: lint test
	uv run ruff format --check .

lint:
	uv run ruff check .

format:
	uv run ruff format .

fix:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

cov:
	uv run pytest --cov=src --cov-report=term-missing