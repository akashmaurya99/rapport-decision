# RAPPORT pipeline. Each target maps to one script under scripts/v2.
#
# The default target set is the v3 run: a 1B-token from-scratch corpus plus the
# SFT corpus that carries 10% verified distillation rows. `make help` lists
# everything. Use PYTHON=... to override the interpreter.

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

# --- data -------------------------------------------------------------------
CORPUS ?= data/rapport_corpus_1b
PILOT ?= data/rapport_corpus
SFT_DATA ?= data/v3
REAL_DATA ?= data/v2
TOKENIZER ?= $(CORPUS)/input/tokenizer

# --- run --------------------------------------------------------------------
RUNS ?= runs/v3
TOKENS ?= 1000000000
PILOT_TOKENS ?= 300000000
BATCH ?= 24
ACCUM ?= 3
SEQ_PLAN ?= 512:0.35,1024:0.25,2048:0.40
LC_FRAC ?= 0.25
LAYOUT_FRAC ?= 0.05
DTYPE ?= bfloat16
EPOCHS ?= 3
SFT_BATCH ?= 16
SFT_ACCUM ?= 4
WEIGHTS ?= choice=2.0,scoring=1.5,risk=1.5
DISTILL_SHARE ?= 0.10
BUNDLE ?= $(RUNS)/bundle
REPORT ?= $(RUNS)/report_test/report.json

.PHONY: help install test lint data-status preflight corpus distill near-dup decontaminate \
        tokenizer pretrain pilot train eval eval-bundle export predict verify ui smoke all clean

help:
	@echo "Data:"
	@echo "  make distill        build $(SFT_DATA): real rows + verified distillation (SFT only)"
	@echo "  make data-status    inventory + consistency gate (non-zero exit = do not train)"
	@echo "  make preflight      end-to-end readiness check; does NOT train"
	@echo "  make near-dup       MinHash near-duplicate report over $(SFT_DATA)"
	@echo "  make decontaminate 13-gram overlap report against a benchmark file"
	@echo ""
	@echo "Train (v3, one 24 GB GPU):"
	@echo "  make smoke          short throughput/VRAM gate before paying for a full run"
	@echo "  make pretrain       from-scratch MLM on the 1B stream (0% synthetic)"
	@echo "  make pilot          same recipe on the 300M pilot corpus"
	@echo "  make train          multi-task SFT on real + 10% distillation"
	@echo "  make eval           held-out evaluation + calibration (from a checkpoint)"
	@echo "  make eval-bundle    verify the shipped bundle on held-out data"
	@echo "  make export         deployable bundle + SHA256SUMS"
	@echo "  make verify         verify bundle checksums, load, smoke prediction"
	@echo "  make predict        print the bundle reliability policy"
	@echo "  make ui             local Gradio tester"
	@echo ""
	@echo "Repo: install / test / lint / clean"
	@echo "Overrides: CORPUS= SFT_DATA= RUNS= TOKENS= BATCH= ACCUM= SEQ_PLAN= EPOCHS="

install:
	$(PYTHON) -m pip install -e .[dev]

test:
	$(PYTHON) -m pytest tests/v2 -q

lint:
	$(PYTHON) -m ruff check src scripts tests app.py

data-status:
	$(PYTHON) -m scripts.v2.data_status --tokens-dir $(CORPUS) --sft-dir $(SFT_DATA)

preflight:
	$(PYTHON) -m scripts.v2.preflight --corpus-dir $(CORPUS) --sft-dir $(SFT_DATA) \
		--tokenizer $(TOKENIZER)

distill:
	$(PYTHON) -m scripts.v2.build_distill_corpus --real-dir $(REAL_DATA) --out $(SFT_DATA) \
		--max-share $(DISTILL_SHARE)

near-dup:
	$(PYTHON) -m scripts.v2.near_dup --sft-dir $(SFT_DATA) --out $(SFT_DATA)/near_dup_report.json

decontaminate:
	@test -n "$(BENCHMARK)" || (echo "set BENCHMARK=/path/to/benchmark.parquet" && exit 2)
	$(PYTHON) -m scripts.v2.decontaminate --sft-dir $(SFT_DATA) --benchmark $(BENCHMARK) \
		--ngram 13 --out $(SFT_DATA)/decontamination_report.json

corpus:
	$(PYTHON) -m scripts.v2.build_corpus --out $(REAL_DATA) --per-family 40000

tokenizer:
	$(PYTHON) -m scripts.v2.train_tokenizer --data $(REAL_DATA)/train.parquet \
		--out $(TOKENIZER) --vocab-size 16384

smoke:
	$(PYTHON) -m scripts.v2.pretrain_mlm --tokens-dir $(CORPUS) --tokenizer $(TOKENIZER) \
		--out $(RUNS)/smoke.pt --steps 60 --batch 8 --accum 1 --seq-plan "512:0.5,2048:0.5" \
		--long-context-frac 0.5 --dtype $(DTYPE) --log-every 10 --eval-every 30 \
		--eval-batches 4 --save-every 30 --dev-permille 15 --dev-docs 256

pretrain:
	$(PYTHON) -m scripts.v2.pretrain_mlm --tokens-dir $(CORPUS) --tokenizer $(TOKENIZER) \
		--out $(RUNS)/pretrain.pt --tokens-target $(TOKENS) --batch $(BATCH) --accum $(ACCUM) \
		--seq-plan "$(SEQ_PLAN)" --long-context-frac $(LC_FRAC) --dtype $(DTYPE) \
		--layout-data $(SFT_DATA)/train.parquet --layout-frac $(LAYOUT_FRAC) \
		--eval-every 500 --eval-batches 32 --log-every 25 --save-every 250

pilot:
	$(PYTHON) -m scripts.v2.pretrain_mlm --tokens-dir $(PILOT) --tokenizer $(PILOT)/input/tokenizer \
		--out $(RUNS)/pilot.pt --tokens-target $(PILOT_TOKENS) --batch $(BATCH) --accum $(ACCUM) \
		--seq-plan "$(SEQ_PLAN)" --long-context-frac $(LC_FRAC) --dtype $(DTYPE) \
		--layout-data $(SFT_DATA)/train.parquet --layout-frac $(LAYOUT_FRAC) \
		--eval-every 250 --save-every 250

train:
	$(PYTHON) -m scripts.v2.train_sft --data-dir $(SFT_DATA) --tokenizer $(TOKENIZER) \
		--init $(RUNS)/pretrain-best.pt --out $(RUNS)/sft --epochs $(EPOCHS) \
		--batch $(SFT_BATCH) --accum $(SFT_ACCUM) --dtype $(DTYPE) \
		--family-weights "$(WEIGHTS)" --eval-every 250 --patience 4

eval:
	$(PYTHON) -m scripts.v2.evaluate --data-dir $(SFT_DATA) --tokenizer $(TOKENIZER) \
		--checkpoint $(RUNS)/sft/best.pt --out $(RUNS)/report --dtype $(DTYPE)

eval-bundle:
	$(PYTHON) -m scripts.v2.evaluate_bundle --bundle $(BUNDLE) --data-dir $(SFT_DATA) \
		--out $(RUNS)/report_test

export:
	$(PYTHON) -m scripts.v2.export --checkpoint $(RUNS)/sft/best.pt \
		--tokenizer $(TOKENIZER) --out $(BUNDLE) --calibration $(RUNS)/report/calibration.json \
		--report $(REPORT)

predict:
	$(PYTHON) -m scripts.v2.predict --bundle $(BUNDLE) --policy

verify:
	$(PYTHON) -m scripts.v2.verify_bundle --bundle $(BUNDLE)

ui:
	RAPPORT_BUNDLE=$(BUNDLE) $(PYTHON) app.py

all: distill data-status preflight pretrain train eval export verify

clean:
	rm -rf $(RUNS) .pytest_cache .ruff_cache
