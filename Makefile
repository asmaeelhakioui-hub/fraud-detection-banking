export PYTHONPATH := src:.
PYTHON ?= python3

.PHONY: install train api dashboard stream test

install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) -m fraud.train

api:
	$(PYTHON) -m uvicorn api.main:app --reload --port 8000

dashboard:
	$(PYTHON) -m streamlit run app/dashboard.py

stream:
	$(PYTHON) scripts/stream_simulator.py --with-frauds --limit 1500

test:
	$(PYTHON) -m pytest -q
