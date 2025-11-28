PYTHON ?= python
CONFIG ?= configs/train.yaml
INFER_CONFIG ?= configs/inference.yaml

.PHONY: install train infer streamlit lint

install:
	$(PYTHON) -m pip install -e .

train:
	$(PYTHON) -m psb_recsys.pipelines.train --config $(CONFIG)

infer:
	$(PYTHON) -m psb_recsys.pipelines.offline_infer --config $(INFER_CONFIG)

streamlit:
	streamlit run streamlit_app/main.py -- --config $(INFER_CONFIG)

lint:
	ruff check src/

