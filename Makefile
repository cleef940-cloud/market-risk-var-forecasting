PYTHON ?= python3
NOTEBOOK := notebooks/analysis.ipynb

.PHONY: data analysis notebook all clean

data:
	$(PYTHON) scripts/download_data.py

analysis:
	$(PYTHON) -m src.pipeline

notebook:
	$(PYTHON) -m nbconvert --to notebook --execute --inplace $(NOTEBOOK) --ExecutePreprocessor.timeout=1800

all: analysis notebook

clean:
	rm -rf results/*.csv results/*.json figures/*.png
