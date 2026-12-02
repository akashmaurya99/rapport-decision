# RAPPORT v2 pipeline. Each target maps to one script under scripts/v2.
PYTHON ?= python
DATA ?= data/v2
TOKENIZER ?= artifacts/v2/tokenizer
RUNS ?= runs/v2
PER_FAMILY ?= 40000
VOCAB ?= 16384
STEPS ?= 6000
EPOCHS ?= 3

.PHONY: help install test corpus tokenizer pretrain train eval export predict verify all clean

help:
	@echo "RAPPORT v2 targets:"
	@echo "  make install    pip install -e .[dev]"
	@echo "  make test       run the v2 unit suite"
	@echo "  make corpus     build data/v2 from permissive sources"
	@echo "  make tokenizer  train the byte-level BPE tokenizer"
	@echo "  make pretrain   masked-language-model pretraining (from random init)"
	@echo "  make train      multi-task supervised fine-tuning (dev selection)"
	@echo "  make eval       held-out evaluation + calibration"
	@echo "  make export     deployable safetensors + tokenizer + calibration bundle"
	@echo "  make predict    print the bundle reliability policy (CLI smoke)"
	@echo "  make verify     verify bundle checksums + load + smoke prediction"
	@echo "  make all        corpus -> tokenizer -> pretrain -> train -> eval"
	@echo ""
	@echo "Overrides: DATA=... TOKENIZER=... RUNS=... PER_FAMILY=... STEPS=... EPOCHS=..."

install:
	$(PYTHON) -m pip install -e .[dev]

test:
	$(PYTHON) -m pytest tests/v2 -q

corpus:
	$(PYTHON) -m scripts.v2.build_corpus --out $(DATA) --per-family $(PER_FAMILY)

tokenizer:
	$(PYTHON) -m scripts.v2.train_tokenizer --data $(DATA)/train.parquet \
		--out $(TOKENIZER) --vocab-size $(VOCAB)

pretrain:
	$(PYTHON) -m scripts.v2.pretrain_mlm --data $(DATA)/train.parquet \
		--tokenizer $(TOKENIZER) --out $(RUNS)/pretrain.pt --steps $(STEPS)

train:
	$(PYTHON) -m scripts.v2.train_sft --data-dir $(DATA) --tokenizer $(TOKENIZER) \
		--init $(RUNS)/pretrain.pt --out $(RUNS)/sft --epochs $(EPOCHS)

eval:
	$(PYTHON) -m scripts.v2.evaluate --data-dir $(DATA) --tokenizer $(TOKENIZER) \
		--checkpoint $(RUNS)/sft/best.pt --out $(RUNS)/report

export:
	$(PYTHON) -m scripts.v2.export --checkpoint $(RUNS)/sft/best.pt \
		--tokenizer $(TOKENIZER) --out $(RUNS)/bundle \
		--calibration $(RUNS)/report/calibration.json

predict:
	$(PYTHON) -m scripts.v2.predict --bundle $(RUNS)/bundle --policy

verify:
	$(PYTHON) -m scripts.v2.verify_bundle --bundle $(RUNS)/bundle

all: corpus tokenizer pretrain train eval export

clean:
	rm -rf $(RUNS) $(TOKENIZER) .pytest_cache
