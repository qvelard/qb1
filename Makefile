.PHONY: install lint format test

install:
	uv pip install -e ".[locomotion,vln,wm,hub,dev]"

lint:
	ruff check src tests isaaclab ros2
	ruff format --check src tests isaaclab ros2
	mypy

format:
	ruff check --fix src tests isaaclab ros2
	ruff format src tests isaaclab ros2

test:
	pytest -q
