.PHONY: clean test ty

test: .venv
	uv run pytest -s -v -x

.venv:
	uv sync

coverage.xml: .venv
	uv run pytest --junitxml=junit.xml --cov=cccrise --cov-report xml:coverage.xml

ty: .venv
	uv run ty check cccrise

clean:
	rm -rf .coverage coverage.xml junit.xml
