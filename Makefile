# RAPPORT v2 pipeline. Each target maps to one script under scripts/v2.
PYTHON ?= python
DATA ?= data/v2
TOKENIZER ?= artifacts/v2/tokenizer
RUNS ?= runs/v2
PER_FAMILY ?= 40000
VOCAB ?= 16384
STEPS ?= 1250
EPOCHS ?= 1
MAX_LEN ?= 576
WEIGHTS ?= choice=2.0,scoring=1.5,risk=1.5
SFT_OUT ?= $(RUNS)/sft_v21

.PHONY: help install test corpus tokenizer pretrain train eval export predict verify ui all clean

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
	@echo "  make ui         launch the local Gradio tester (BUNDLE=... to override)"
	@echo "  make all        corpus -> tokenizer -> pretrain -> train -> eval -> export -> verify"
	@echo ""
	@echo "Overrides: DATA=... TOKENIZER=... RUNS=... PER_FAMILY=... STEPS=... EPOCHS=... MAX_LEN=... WEIGHTS=..."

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
		--tokenizer $(TOKENIZER) --out $(RUNS)/pretrain.pt --steps $(STEPS) \
		--batch 32 --accum 2 --seq 512 --lr 6e-4 --eval-every 250 --save-every 250

train:
	$(PYTHON) -m scripts.v2.train_sft --data-dir $(DATA) --tokenizer $(TOKENIZER) \
		--init $(RUNS)/pretrain.pt --out $(SFT_OUT) --epochs $(EPOCHS) \
		--batch 32 --accum 2 --max-len $(MAX_LEN) --family-weights "$(WEIGHTS)" \
		--eval-every 250 --patience 3 --lr 2e-4 --head-lr 1e-3

eval:
	$(PYTHON) -m scripts.v2.evaluate --data-dir $(DATA) --tokenizer $(TOKENIZER) \
		--checkpoint $(SFT_OUT)/best.pt --out $(RUNS)/report_v21

export:
	$(PYTHON) -m scripts.v2.export --checkpoint $(SFT_OUT)/best.pt \
		--tokenizer $(TOKENIZER) --out $(RUNS)/bundle_v21 \
		--calibration $(RUNS)/report_v21/calibration.json

predict:
	$(PYTHON) -m scripts.v2.predict --bundle $(RUNS)/bundle_v21 --policy

verify:
	$(PYTHON) -m scripts.v2.verify_bundle --bundle $(RUNS)/bundle_v21

BUNDLE ?= $(RUNS)/bundle_v21
ui:
	RAPPORT_BUNDLE=$(BUNDLE) $(PYTHON) app.py

all: corpus tokenizer pretrain train eval export verify

clean:
	rm -rf $(RUNS) $(TOKENIZER) .pytest_cache
