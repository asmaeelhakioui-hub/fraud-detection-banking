export PYTHONPATH := src:.

install:
	pip install -r requirements.txt

train:
	python -m fraud.train

api:
	uvicorn api.main:app --reload --port 8000

dashboard:
	streamlit run app/dashboard.py

stream:
	python scripts/stream_simulator.py --with-frauds --limit 1500

test:
	pytest -q
