.PHONY: check lint type test requirements

# The Space is its own project (Python 3.12, as ZeroGPU runs it), with its own environment.
export UV_PROJECT_ENVIRONMENT := .venv

check: lint type test  ## Everything CI would run

lint:
	uv run ruff format --check .
	uv run ruff check .

type:
	uv run ty check explorer app.py

test:
	uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-fail-under=100

# The Space image installs gradio (its sdk_version), spaces and torch itself: pinning them again conflicts.
requirements:  ## What the Space installs on top, from uv.lock
	uv export --frozen --no-dev --no-hashes --no-emit-project \
		--no-emit-package gradio --no-emit-package spaces --no-emit-package torch -o requirements.txt
