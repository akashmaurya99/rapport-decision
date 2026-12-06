# Running training on Kaggle

Two batch kernels, both server-side: once submitted they run even if the local
machine is off. A session is capped at **12 h** and the free tier gives **30 GPU
hours per week**.

| Kernel | Script | Purpose |
|---|---|---|
| `akashmaurya99/rapport-1b-pretrain-2x-t4` | `kaggle/train_1b.py` | 1B-token from-scratch pretraining on 2× T4 |
| `akashmaurya99/rapport-gpu-gate-2x-t4` | `kaggle/gpu_check.py` | proves both GPUs are real and measures DDP speedup |

## What the pretrain kernel guarantees

1. **Data**: `manifest.json` is fetched first, so the driver knows exactly which
   42 shard/offset files must exist; it downloads the `shards/` and `input/`
   folders with retries, places files by name, then runs `sha256sum -c`.
2. **Preflight**: tokenizer, all shards, the model, and an MLM step.
3. **2-GPU gate**: 6 steps single-GPU vs DDP at 512 and 2048. It refuses to train
   unless `device_count == 2` and the speedup is ≥ 1.5×. Measured on the passing
   run: **184k tok/s at seq 2048**, **9.15 GB VRAM per GPU**.
4. **Budget**: the token count is derived from the measured throughput and the
   *remaining* session time, capped at 1B. The run therefore ends before the
   12 h limit instead of being killed mid-step.
5. **Checkpoints**: every 250 steps, plus a `pretrain-gate.pt` at ~300M tokens
   (the pilot artifact inside the 1B run) and `pretrain-best.pt` by dev loss.
6. **Artifacts**: `rapport_pretrain_artifacts.zip` in the kernel **Output** tab.

## Accessing results

After the kernel finishes, open the notebook's **Output** tab and download
`rapport_pretrain_artifacts.zip`. It contains:

```
pretrain.pt          latest checkpoint
pretrain-best.pt     best dev loss
pretrain-gate.pt     ~300M-token checkpoint
SUMMARY.json         plan, throughput, gate, stage, artifacts
train.log            full training log
```

Mid-run checkpoints live in `/kaggle/working/checkpoints/`, which Kaggle only
publishes when the kernel completes. The budget is sized so it completes; a
session that is manually cancelled loses the tail, which is why the 300M gate
checkpoint exists.

## SFT stage

`kaggle/train_sft.py` looks for the pretrained checkpoint and the SFT corpus in
`/kaggle/input`, then trains, evaluates, exports a verified bundle and zips it.

Attach data one of two ways:

- **Preferred:** upload `data/v3` (136 MB, 5 parquet files) as a private Kaggle
  Dataset and attach it; upload `pretrain-best.pt` the same way, or attach the
  pretrain kernel's output as a data source.
- **Fallback:** the driver rebuilds `data/v2` + `data/v3` from the permissive
  sources over the network (about 30–40 min of CPU), then uses the 1B corpus
  tokenizer from Drive.

SFT runs on **both T4s with DDP** (`torchrun --nproc_per_node=2`), batch 8 per
rank with activation checkpointing. Before the long job the driver launches a
2-step, 2-rank self-test; on failure it prints the per-rank traceback (torchrun
`--tee 3 --log-dir`) and falls back to one GPU at batch 16 so the run still
completes. The last run passed the self-test and used both GPUs.

Every parameter — including the conditional heads' biases — is forced into the
loss graph with a zero-coefficient term, which is what lets DDP run with
`find_unused_parameters=False` (the configuration pretraining already proved).

## Why the driver cannot publish a dataset itself

Kaggle batch kernels do not receive API credentials, so the run cannot push
checkpoints to a Dataset between steps. The durable artifact is the final zip.
Uploading the corpus and `data/v3` as datasets is worth doing because it cuts
each session's setup by 10–30 min and makes reruns cheap.

## Re-submitting

```python
# from an agent session with the Kaggle MCP
tools.kaggle.save_notebook({request: {
  "id": <kernel_id>, "text": <bootstrap>, "kernelType": "script",
  "language": "python", "enableGpu": True, "enableInternet": True,
  "sessionTimeoutSeconds": 43200, "kernelExecutionType": "SaveAndRunAll",
}})
```

The bootstrap clones `https://github.com/akashmaurya99/rapport-decision`, resets
to `origin/main`, installs `tokenizers safetensors gdown`, and runs the driver.
Every fix therefore reaches Kaggle by pushing to `main`.
