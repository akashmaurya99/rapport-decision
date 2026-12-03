from __future__ import annotations

from src.v2.textsim import (
    candidate_pairs,
    clusters,
    minhash,
    params,
    shingle_hashes,
    signatures,
    word_ngrams,
)

PARAGRAPH = (
    "The committee reviewed the proposal and rejected it after a long debate about "
    "cost, timing and the effect on the surrounding neighbourhood. Members said the "
    "budget was unrealistic, the schedule was too tight, and the consultation had "
    "been rushed. A revised proposal is expected before the next council meeting."
)


def test_word_ngrams_find_a_shared_phrase():
    left = word_ngrams("the quick brown fox jumps over the lazy dog", 3)
    right = word_ngrams("then the quick brown fox jumps somewhere else", 3)
    assert left and right
    assert left & right


def test_identical_documents_have_identical_signatures():
    a, b = params(64, 13)
    first = minhash(shingle_hashes(PARAGRAPH), a, b)
    second = minhash(shingle_hashes(PARAGRAPH), a, b)
    assert (first == second).all()


def test_unrelated_documents_have_different_signatures():
    a, b = params(64, 13)
    first = minhash(shingle_hashes(PARAGRAPH), a, b)
    second = minhash(
        shingle_hashes("Stock markets fell sharply after the central bank raised rates again."),
        a,
        b,
    )
    assert (first != second).mean() > 0.8


def test_short_texts_have_no_shingles():
    assert shingle_hashes("yes").size == 0
    assert word_ngrams("too short", 5) == set()


def test_candidate_pairs_and_clusters_merge_a_near_duplicate():
    variant = PARAGRAPH.replace("long debate", "lengthy debate")
    texts = [PARAGRAPH, variant, "A completely different sentence about ocean currents."]
    matrix = signatures(texts, num_hashes=64, seed=13)
    pairs = candidate_pairs(matrix, bands=16, rows=4)
    assert any({i, j} == {0, 1} for i, j, _ in pairs)
    mapping = clusters(pairs, len(texts))
    assert mapping[0] == mapping[1]
    assert mapping[2] != mapping[0]


def test_same_hash_seed_reproduces_the_estimate():
    variant = PARAGRAPH.replace("long debate", "lengthy debate")
    first = signatures([PARAGRAPH, variant], num_hashes=64, seed=13)
    second = signatures([PARAGRAPH, variant], num_hashes=64, seed=13)
    assert (first == second).all()
    other = signatures([PARAGRAPH, variant], num_hashes=64, seed=99)
    assert (first != other).any()
