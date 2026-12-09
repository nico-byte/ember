# Ember Makefile

MOJO := uv run mojo
SOURCES := ember test experiments main.mojo benchmark_matmul.mojo

.PHONY: help test list-tests run bench mnist-data mnist sd19-data sd19 format clean

help:
	@echo "Ember Build System"
	@echo "=========================="
	@echo "Available targets:"
	@echo "  test        - Run all Mojo tests"
	@echo "  list-tests  - List available test files"
	@echo "  run         - Run main.mojo (matmul timings + Linear demo)"
	@echo "  bench       - Run the GFLOP/s benchmark and plot it"
	@echo "  mnist-data  - Download MNIST into data/mnist/"
	@echo "  mnist       - Train the MNIST MLP example"
	@echo "  sd19-data   - Download NIST SD19 (~1 GB) and sample 128x128 digits"
	@echo "  sd19        - Train the SD19 digits MLP (large matmuls)"
	@echo "  format      - Format Mojo and Python sources"
	@echo "  clean       - Clean build artifacts"

test:
	@echo "Running Mojo Test Suite..."
	@cd test && uv run python3 run.py

list-tests:
	@cd test && uv run python3 run.py --list

run:
	@$(MOJO) run -I . main.mojo

bench:
	@$(MOJO) run -I . benchmark_matmul.mojo

mnist-data:
	@uv run python experiments/mnist/download.py

mnist:
	@$(MOJO) run -I . experiments/mnist/train.mojo

sd19-data:
	@uv run python experiments/sd19/download.py

sd19:
	@$(MOJO) run -I . experiments/sd19/train.mojo

format:
	@$(MOJO) format $(SOURCES)
	@uv run ruff format .

clean:
	@find . -name "*.pyc" -delete
	@find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	@find . -name "temp_*_test.mojo" -delete 2>/dev/null || true
	@echo "Clean complete"
