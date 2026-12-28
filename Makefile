install:
	uv sync
run:
	uv run src/main.py
debug:
	uv run python -m pdb -m src/main.py
clean:
	rm -rf $$(find . -name "__pycache__")
	rm -rf $$(find . -name ".mypy_cache")
lint:
	uv run flake8 src/
	uv run mypy src/ --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
lint-strict:
	uv run mypy src/ --strict
