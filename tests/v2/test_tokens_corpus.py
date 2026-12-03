from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from src.v2.tokens_corpus import TokenCorpus


def make_corpus(root, docs, *, finished=True, digests=False):
    """Write a one-shard corpus with ``docs`` (lists of token ids)."""
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stream = np.concatenate([np.asarray(doc, dtype=np.uint16) for doc in docs])
    ends = np.cumsum([len(doc) for doc in docs]).astype(np.int64)
    np.save(shard_dir / "docs_00000.npy", ends)
    stream.tofile(shard_dir / "tokens_00000.bin")
    entry = {
        "file": "tokens_00000.bin",
        "offsets": "docs_00000.npy",
        "tokens": int(stream.size),
        "docs": len(docs),
    }
    if digests:
        entry["sha256"] = hashlib.sha256(
            (shard_dir / "tokens_00000.bin").read_bytes()
        ).hexdigest()
    manifest = {
        "finished": finished,
        "tokens": int(stream.size),
        "docs": len(docs),
        "shards": [entry],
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


def test_document_split_is_pure_and_near_the_requested_rate(tmp_path):
    make_corpus(tmp_path, [[1, 2]] * 4000)
    corpus = TokenCorpus(tmp_path, dev_permille=100)
    dev = [doc for doc in range(corpus.num_docs) if corpus.split_of_doc(doc) == "dev"]
    assert dev
    assert len(dev) / corpus.num_docs == pytest.approx(0.1, abs=0.03)
    fresh = TokenCorpus(tmp_path, dev_permille=100)
    assert [corpus.split_of_doc(doc) for doc in range(200)] == [
        fresh.split_of_doc(doc) for doc in range(200)
    ]
    assert corpus.stats()["dev_docs"] == len(dev)


def test_train_windows_never_touch_a_dev_document(tmp_path):
    docs = [[value] * 4 for value in range(1, 1201)]
    make_corpus(tmp_path, docs)
    corpus = TokenCorpus(tmp_path, dev_permille=200)
    dev_docs = {doc for doc in range(corpus.num_docs) if corpus.split_of_doc(doc) == "dev"}
    assert dev_docs
    ends = np.cumsum([len(doc) for doc in docs])
    covered: set[int] = set()
    for seq in (4, 6, 8):
        for window_id in range(corpus.window_count(seq)):
            if not corpus.is_train_window(window_id, seq):
                continue
            shard, start, stop = corpus.window_docs(window_id, seq)
            first = int(np.searchsorted(ends, start, side="right"))
            last = int(np.searchsorted(ends, stop - 1, side="right"))
            covered.update(range(first, last + 1))
    # This is the property that makes dev loss honest across sequence lengths.
    assert covered.isdisjoint(dev_docs)


def test_dev_documents_are_fixed_held_out_and_batch_padded(tmp_path):
    docs = [[value] * 5 for value in range(1, 4001)]
    make_corpus(tmp_path, docs)
    corpus = TokenCorpus(tmp_path, dev_permille=200)
    first = corpus.dev_documents(32, np.random.default_rng(0))
    second = corpus.dev_documents(32, np.random.default_rng(0))
    assert first.tolist() == second.tolist()
    assert first.size == 32 and np.all(np.diff(first) > 0)
    assert all(corpus.split_of_doc(int(doc)) == "dev" for doc in first)

    batch = corpus.batch_documents(first, 8)
    assert batch["input_ids"].shape == (32, 8)
    # A 5-token document is padded to 8 and isolated as block 1.
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    assert set(batch["block_ids"][0].tolist()) <= {0, 1}


def test_long_dev_document_keeps_head_and_tail(tmp_path):
    tokens = list(range(1, 51))
    make_corpus(tmp_path, [tokens])
    corpus = TokenCorpus(tmp_path, dev_permille=500)
    batch = corpus.batch_documents(np.asarray([0]), 10)
    kept = batch["input_ids"][0].tolist()
    assert kept[0] == 1 and kept[-1] == 50
    assert len(kept) == 10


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


def test_optional_digest_check_catches_a_corrupted_shard(tmp_path):
    make_corpus(tmp_path, [[1, 2], [3, 4]], digests=True)
    TokenCorpus(tmp_path, check_sha256=True)  # intact
    path = tmp_path / "shards" / "tokens_00000.bin"
    data = bytearray(path.read_bytes())
    data[0] = (data[0] + 1) % 256
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256"):
        TokenCorpus(tmp_path, check_sha256=True)
