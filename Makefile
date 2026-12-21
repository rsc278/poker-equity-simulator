PY ?= python3

.PHONY: all data fit validate model figures test

all: data fit validate model figures

data:
	bash scripts/get_handhistories.sh
	$(PY) scripts/extract_decisions.py

fit:
	$(PY) scripts/fit_responses.py

validate:
	$(PY) scripts/validate_ranges.py

model:
	$(PY) scripts/run_model.py

figures:
	$(PY) scripts/make_figures.py

test:
	$(PY) -m pytest -q
