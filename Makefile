.PHONY: test smoke lint typecheck

test:
	pytest -q

smoke:
	bash scripts/run_smoke.sh

lint:
	ruff check .

typecheck:
	mypy pcgota
