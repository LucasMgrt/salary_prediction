# Clear the cache
clean-uv-cache:
	@echo "Cleaning uv cache..."
	uv cache clean
	@echo "uv cache cleaned successfully!"

clean-pytest-cache:
	@echo "Cleaning pytest cache..."
	pytest --cache-clear
	@echo "pytest cache cleaned successfully!"

# Clean the project caches.
clean-caches:
	rm -f .coverage*
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf .pytest_cache/

# Clean local MLflow folders
clean-mlruns: # Clean local MLflow folders.
	rm -rf mlruns/*

# Clean the Python caches.
clean-python:
	find . -type f -name '*.py[co]' -delete
	find . -type d -name __pycache__ -delete

# Clean the project install.
clean-install:
	rm -rf .venv/
	rm -f uv.lock

# Clean the project packages.
clean-packages:
	rm -rf dist/

# Clean the project generated outputs.
clean-outputs:
	rm -rf outputs/*.*

# Run all the cleaners
cleaners: clean-mlruns clean-install clean-packages clean-outputs clean-python