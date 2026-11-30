.PHONY: install lint test test-fast check report lap mpc

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests && ruff format --check src tests && mypy src

test:
	pytest

test-fast:
	pytest -m "not slow and not network"

check: lint test

report:
	erslab report

lap:
	erslab lap Monza --rules 2026

mpc:
	erslab mpc Monza --rules 2026 --laps 3
