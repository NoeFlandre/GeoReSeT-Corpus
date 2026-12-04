.PHONY: sync format check lint dead-code duplicates type test crap mutate docs run hero

sync:
	uv sync

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint type test crap docs  ## Everything CI runs

lint: dead-code duplicates
	uv run ruff format --check .
	uv run ruff check .

dead-code:
	uv run vulture

duplicates:
	uv run pylint --disable=all --enable=duplicate-code src tests tools

type:
	uv run ty check src tools tests

test:
	uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json --cov-fail-under=100

crap: test
	uv run python -m tools.crap coverage.json 6

mutate:
	OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES uv run mutmut run --max-children 4  # macOS: forked children may touch Objective-C
	uv run mutmut results

docs:
	uv run mkdocs build --strict

run:  ## Download, build, write the card and publish to the Hub
	uv run georeset run --publish

# The pipeline drawing at the top of the dataset card (Node, rough.js): test it and render src/georeset/publish/assets/hero.png.
hero:
	cd tools/hero && npm ci && npm test && npm run build
