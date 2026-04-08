.PHONY: install test lint format dashboard generate-data clean

PYTHON := python
PIP := pip

install:
	$(PIP) install -e ".[dev]"

test:
	PYTHONPATH=src pytest tests/ -v

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

dashboard:
	PYTHONPATH=src streamlit run dashboard/app.py

generate-data:
	PYTHONPATH=src $(PYTHON) -c "from lifecycle.data.synthetic import generate_dataset; import pickle; data = generate_dataset(); pickle.dump(data, open('data/dataset.pkl', 'wb')); print('Dataset generated and saved to data/dataset.pkl')"

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
