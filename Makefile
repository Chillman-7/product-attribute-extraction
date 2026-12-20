PY ?= python

.PHONY: install test lint demo clean
install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

demo:
	bash run_pipeline.sh 3

clean:
	rm -rf local_run data/demo __pycache__ .pytest_cache
