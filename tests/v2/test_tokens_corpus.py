from __future__ import annotations

import json

import numpy as np
import pytest

from src.v2.tokens_corpus import TokenCorpus


def make_corpus(root, docs, *, finished=True):
    """Write a one-shard corpus with ``docs`` (lists of token ids)."""
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stream = np.concatenate([np.asarray(doc, dtype=np.uint16) for doc in docs])
    ends = np.cumsum([len(doc) for doc in docs]).astype(np.int64)
    np.save(shard_dir / "docs_00000.npy", ends)
    stream.tofile(shard_dir / "tokens_00000.bin")
    manifest = {
        "finished": finished,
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
    (root / "manifest.json").write_text(json.dumps(manifest))
    return stream


def test_windows_pack_documents_and_block_ids_isolate_them(tmp_path):
    # Three 2-token documents: one window of 4 tokens holds two documents, so
    # the second document must be block 2 and never see block 1's tokens.
    make_corpus(tmp_path, [[100, 101], [200, 201], [300, 301]])
    corpus = TokenCorpus(tmp_path)
    assert corpus.num_tokens == 6
    assert corpus.num_docs == 3
    assert corpus.window_count(4) == 2

    batch = corpus.batch(np.asarray([0]), 4)
    assert batch["input_ids"][0].tolist() == [100, 101, 200, 201]
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 1]
    assert batch["block_ids"][0].tolist() == [1, 1, 2, 2]
    assert batch["block_ids"].min() >= 1


def test_tail_window_is_padded_and_masked(tmp_path):
    make_corpus(tmp_path, [[1, 2, 3, 4], [5, 6, 7, 8], [9]])
    corpus = TokenCorpus(tmp_path)
    batch = corpus.batch(np.asarray([2]), 4)
    assert batch["input_ids"][0].tolist() == [9, 0, 0, 0]
    assert batch["attention_mask"][0].tolist() == [1, 0, 0, 0]
    assert batch["block_ids"][0].tolist() == [1, 0, 0, 0]


def test_windows_are_addressable_across_shards(tmp_path):
    make_corpus(tmp_path, [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
    corpus = TokenCorpus(tmp_path)
    seen = []
    for window_id in range(corpus.window_count(2)):
        seen.extend(corpus.batch(np.asarray([window_id]), 2)["input_ids"][0].tolist())
    assert seen == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def test_split_is_a_pure_function_of_the_window_id(tmp_path):
    make_corpus(tmp_path, [[1, 2]] * 4000)
    corpus = TokenCorpus(tmp_path, dev_permille=100)
    windows = corpus.window_count(2)
    train = [w for w in range(windows) if corpus.split_of(w) == "train"]
    dev = [w for w in range(windows) if corpus.split_of(w) == "dev"]
    assert train and dev
    assert len(dev) / windows == pytest.approx(0.1, abs=0.03)
    assert set(train).isdisjoint(dev)
    # A fresh instance must agree: the split cannot depend on sampling order.
    assert corpus.split_of(7) == TokenCorpus(tmp_path, dev_permille=100).split_of(7)


def test_sample_window_ids_respects_the_split(tmp_path):
    make_corpus(tmp_path, [[1, 2]] * 2000)
    corpus = TokenCorpus(tmp_path, dev_permille=100)
    rng = np.random.default_rng(0)
    train_ids = corpus.sample_window_ids(2, 64, rng, split="train")
    dev_ids = corpus.sample_window_ids(2, 64, rng, split="dev")
    assert train_ids.shape == (64,)
    assert all(corpus.split_of(int(w)) == "train" for w in train_ids)
    assert all(corpus.split_of(int(w)) == "dev" for w in dev_ids)


def test_verify_rejects_offsets_that_do_not_match_the_shard(tmp_path):
    make_corpus(tmp_path, [[1, 2, 3], [4, 5]])
    np.save(tmp_path / "shards" / "docs_00000.npy", np.asarray([3, 4], dtype=np.int64))
    with pytest.raises(ValueError, match="offsets end at"):
        TokenCorpus(tmp_path)


def test_missing_manifest_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        TokenCorpus(tmp_path)


def test_unfinished_manifest_is_usable_but_flagged(tmp_path, capsys):
    make_corpus(tmp_path, [[1, 2], [3, 4]], finished=False)
    corpus = TokenCorpus(tmp_path)
    assert corpus.manifest["finished"] is False
    assert "finished != true" in capsys.readouterr().out
