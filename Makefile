.PHONY: install lint format test

install:
	uv pip install -e ".[locomotion,wm,dev]"

lint:
	ruff check src tests
	ruff format --check src tests
	mypy

format:
	ruff check --fix src tests
	ruff format src tests

test:
	pytest -q
