from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.v2.conftest import choice_row, risk_row


def make_corpus(root, docs, *, dev_permille=0):
    import json

    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stream = np.concatenate([np.asarray(doc, dtype=np.uint16) for doc in docs])
    ends = np.cumsum([len(doc) for doc in docs]).astype(np.int64)
    np.save(shard_dir / "docs_00000.npy", ends)
    stream.tofile(shard_dir / "tokens_00000.bin")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "finished": True,
                "tokens": int(stream.size),
                "docs": len(docs),
                "shards": [
                    {
                        "file": "tokens_00000.bin",
                        "offsets": "docs_00000.npy",
                        "tokens": int(stream.size),
                        "docs": len(docs),
                    }
                ],
            }
        )
    )


def test_shard_source_dev_batches_are_fixed_and_do_not_crash(tmp_path):
    # Regression: the dev sampler used to give up after 8 rounds of 2x draws,
    # so a 1.5% dev split crashed the first eval after ~500 wasted steps.
    make_corpus(tmp_path, [[value] * 6 for value in range(1, 3001)])
    from scripts.v2.pretrain_mlm import ShardBatchSource

    source = ShardBatchSource(str(tmp_path), dev_permille=15, seed=0, dev_seq=8, dev_docs=64)
    first = source.dev_batch(0, 16, 8)
    second = source.dev_batch(0, 16, 8)
    assert first["input_ids"].shape == (16, 8)
    assert torch.equal(first["input_ids"], second["input_ids"])
    assert first["block_ids"].min() >= 0
    # Dev batches must not consume the training generator.
    generator = torch.Generator().manual_seed(1)
    state = generator.get_state()
    source.dev_batch(1, 16, 8)
    assert torch.equal(state, generator.get_state())


def test_shard_source_train_windows_are_disjoint_from_dev_documents(tmp_path):
    make_corpus(tmp_path, [[value] * 6 for value in range(1, 3001)])
    from scripts.v2.pretrain_mlm import ShardBatchSource

    source = ShardBatchSource(str(tmp_path), dev_permille=200, seed=0, dev_seq=8, dev_docs=16)
    train = source.sample(8, 8, torch.Generator().manual_seed(0))
    assert train["input_ids"].shape == (8, 8)
    assert train["attention_mask"].min() == 1
    assert train["block_ids"].min() >= 1  # no header block in packed windows

    corpus = source.corpus
    dev_docs = {int(doc) for doc in corpus.dev_documents(16, np.random.default_rng(0))}
    # Every sampled training window must be a train window by construction.
    for window_id in range(min(corpus.window_count(8), 200)):
        if corpus.is_train_window(window_id, 8):
            shard, start, stop = corpus.window_docs(window_id, 8)
            ends = corpus._doc_ends(shard)
            first = int(np.searchsorted(ends, start, side="right"))
            last = int(np.searchsorted(ends, stop - 1, side="right"))
            assert dev_docs.isdisjoint(range(first, last + 1))


def test_layout_source_brings_dec_and_the_header_block(tokenizer):
    from scripts.v2.pretrain_mlm import LazyRowSource

    rows = [choice_row(), risk_row()]
    source = LazyRowSource(rows, tokenizer, seed=3)
    batch = source.sample(2, 256, torch.Generator().manual_seed(0))
    assert 0 in batch["block_ids"].flatten().tolist()  # the SFT header block exists
    tokens = batch["input_ids"].reshape(-1).tolist()
    assert tokenizer.dec_id in tokens
    assert tokenizer.goal_id in tokens


def test_sft_stream_fingerprint_changes_with_the_stream():
    import argparse

    from scripts.v2.train_sft import _stream_fingerprint
    from src.v2.config import V2Config

    family = {"choice": [choice_row() for _ in range(4)]}
    config = V2Config(vocab_size=600, d_model=64, n_layers=2, n_heads=4, ffn_hidden=128)
    base = argparse.Namespace(batch=2, accum=1, epochs=1, seed=13, family_weights="", max_len=0)
    first = _stream_fingerprint(base, 2, family, config)
    assert first == _stream_fingerprint(base, 2, family, config)
    for change in ({"batch": 3}, {"accum": 2}, {"epochs": 2}, {"family_weights": "choice=2"}):
        other = argparse.Namespace(**{**vars(base), **change})
        assert _stream_fingerprint(other, 2, family, config) != first


def test_tokenizer_rejects_non_contiguous_special_ids(tokenizer):
    from src.v2.tokenizer import V2Tokenizer

    broken = tokenizer._tok

    # A tokenizer whose specials are not 0..N-1 would silently make [SEP] and
    # [DEC] maskable in MLM pretraining, so construction must fail loudly.
    class Fake:
        def __init__(self, inner):
            self._inner = inner
            self.model = inner.model
            self.pre_tokenizer = inner.pre_tokenizer
            self.decoder = inner.decoder

        def token_to_id(self, name):
            value = self._inner.token_to_id(name)
            if value is None:
                return None
            return 0 if name == "[PAD]" else value + 1000

        def get_vocab_size(self):
            return self._inner.get_vocab_size()

    with pytest.raises(ValueError, match="contiguous"):
        V2Tokenizer(Fake(broken))


def test_selfsup_layout_source_builds_a_real_decision_layout(tmp_path, tokenizer):
    import numpy as np

    from scripts.v2.pretrain_mlm import SelfSupLayoutSource
    from src.v2.tokens_corpus import TokenCorpus

    rng = np.random.default_rng(0)
    docs = [rng.integers(16, 16000, size=900, dtype=np.uint16) for _ in range(40)]
    make_corpus(tmp_path, docs)
    corpus = TokenCorpus(str(tmp_path), dev_permille=200)
    source = SelfSupLayoutSource(corpus, tokenizer)
    batch = source.sample(2, 128, torch.Generator().manual_seed(0))

    # collate pads to the longest encoded row, which can be shorter than the budget
    assert batch["input_ids"].shape[0] == 2
    assert 0 < batch["input_ids"].shape[1] <= 128
    assert 0 in batch["block_ids"][0].tolist()  # the SFT header block
    tokens = batch["input_ids"][0].tolist()
    assert tokenizer.dec_id in tokens and tokenizer.opt_id in tokens
    # The true continuation plus three others, all distinct, with a valid gold.
    row = source._row(128, torch.Generator().manual_seed(1))
    assert len(row["options"]) == 4 and len(set(row["options"])) == 4
    assert 0 <= row["labels"]["gold"] < 4
