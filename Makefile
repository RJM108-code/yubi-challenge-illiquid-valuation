PYTHON ?= python
PYTHONPATH_VAL := src

.PHONY: run test benchmark serve docker-build docker-run clean

run:
	PYTHONPATH=$(PYTHONPATH_VAL) $(PYTHON) -m illiquid_valuation.cli run-all

test:
	PYTHONPATH=$(PYTHONPATH_VAL) $(PYTHON) -m pytest tests -q

benchmark:
	PYTHONPATH=$(PYTHONPATH_VAL) $(PYTHON) -m illiquid_valuation.cli benchmark

serve:
	PYTHONPATH=$(PYTHONPATH_VAL) $(PYTHON) -m illiquid_valuation.cli serve --host 0.0.0.0 --port 8080

docker-build:
	docker build -t yubival-engine .

docker-run: docker-build
	docker run --rm yubival-engine

clean:
	rm -rf __pycache__ .pytest_cache src/*.egg-info artifacts
