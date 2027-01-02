# Uses the repo's virtual environment if there is one, else the active Python.
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)

.PHONY: test test-all lint data check figures
test:       ## fast unit tests (CPU, tiny random model, no downloads)
	$(PY) -m pytest -q -m "not slow and not gpu"
test-all:   ## adds tests that need real Llama weights in the local Hugging Face cache
	$(PY) -m pytest -q -m "not gpu"
lint:
	$(PY) -m ruff check .
figures:    ## redraw docs/figures/ from results/
	$(PY) scripts/make_figures.py
data:       ## download the refusal-direction prompt splits and verify their checksums
	$(PY) scripts/fetch_refusal_data.py
check:      ## what to run before every commit: lint, then tests; stops at the first failure
	$(PY) -m ruff check . && $(PY) -m pytest -q -m "not slow and not gpu"
