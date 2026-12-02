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

# The Space image installs gradio (its sdk_version), spaces and torch with its own extras and pins, and
# resolves requirements.txt together with them: so it lists only our other direct dependencies, as ranges.
requirements:  ## What the Space installs on top of its image, from pyproject.toml
	uv run python -c 'import tomllib; d = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]; \
		print("\n".join(r for r in d if r.split(">")[0].split("<")[0] not in {"gradio", "spaces", "torch"}))' \
		> requirements.txt
