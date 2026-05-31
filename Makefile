.PHONY: setup install test run-app train clean help

help:
	@echo "F1 Prediction Model Makefile commands:"
	@echo "  setup        - Create virtual environment and install requirements"
	@echo "  install      - Install Python dependencies"
	@echo "  train        - Run model training pipeline"
	@echo "  run-app      - Start local Streamlit dashboard"
	@echo "  test         - Run unit tests with pytest"
	@echo "  clean        - Remove temporary files, build and cache directories"

setup:
	python3 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt
	./venv/bin/pip install -e .

install:
	pip install -r requirements.txt

train:
	python -m src.models.trainer

run-app:
	streamlit run app/streamlit_app.py

test:
	pytest tests/ -v

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/
