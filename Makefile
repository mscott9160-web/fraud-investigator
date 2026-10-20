.PHONY: data train eval test lint ui

data:
	python -m fraud_investigator.data.ingest

train:
	python -m fraud_investigator.model.train

eval:
	python -m fraud_investigator.model.evaluate

test:
	python -m pytest

lint:
	python -m ruff check src tests

ui:
	python -m fraud_investigator.ui.app
